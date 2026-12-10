"""Refit fixed B and V4 recipes on fresh grouped and held-topic splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics
from v5_baseline import ARTIFACT, OUTPUT
from v31a_claude_specialist import CLAUDE, SETTINGS, blend, select_pool, specialist

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.inference.deploy_v22 import geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data


def run(mode: str, seed: int) -> None:
    frame, _ = load_data()
    labels = np.asarray(MODEL_LABELS)
    y = pd.Index(labels).get_indexer(frame.model)
    groups = frame.prompt_id.to_numpy()
    config = yaml.safe_load(Path("configs/v5/evaluation.yaml").read_text())
    settings = json.loads(SETTINGS.read_text())
    pool = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as source:
        np.testing.assert_array_equal(source["ids"], frame.id)
        lusr = source["vectors"]
    with np.load("artifacts/v4/embeddings/luar.npz") as source:
        np.testing.assert_array_equal(source["ids"], frame.id)
        luar = source["vectors"]
    templates = {
        name: joblib.load(
            Path("artifacts/v2_2") / f"{shard}_release/1.7.1/{name}.joblib"
        )
        for name, shard in (
            ("fused", "lexical"),
            ("lexical", "lexical"),
            ("lusr", "neural"),
        )
    }
    out = {name: np.empty((len(frame), len(labels))) for name in ("B", "V4")}
    with threadpool_limits(limits=2):
        if mode == "topic":
            # Content-only partition creation for evaluation. No candidate features use it.
            prompt_texts = frame.groupby("prompt_id", sort=True).text.agg(" ".join)
            topic = make_pipeline(
                HashingVectorizer(
                    n_features=2**15, ngram_range=(1, 2), stop_words="english"
                ),
                TruncatedSVD(n_components=24, random_state=seed),
                Normalizer(),
                KMeans(n_clusters=5, n_init=20, random_state=seed),
            ).fit_predict(prompt_texts)
            partition = pd.Series(topic, index=prompt_texts.index, name="topic")
            partition.to_csv(OUTPUT / f"topic_partition_{seed}.csv")
            folds = frame.prompt_id.map(partition).to_numpy()
        else:
            folds = grouped_folds(frame, seed)
        for fold in np.unique(folds):
            start = perf_counter()
            held = folds == fold
            train = ~held
            if set(groups[train]) & set(groups[held]) or len(np.unique(y[held])) != len(
                labels
            ):
                raise ValueError("Fold overlaps or lacks class coverage")
            pieces = []
            for name, template in templates.items():
                x = lusr if name == "lusr" else frame.text.to_numpy()
                estimator = clone(template).fit(x[train], frame.model[train])
                pieces.append(aligned_probabilities(estimator, x[held]))
                print(
                    mode, seed, fold, name, round(perf_counter() - start, 2), flush=True
                )
            b = geometric(pieces)
            encoder_head = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
            ).fit(luar[train], frame.model[train])
            extra = aligned_probabilities(encoder_head, luar[held])
            q = specialist(
                frame[train & frame.model.isin(CLAUDE)], pool, frame[held], settings
            )
            out["B"][held] = b
            out["V4"][held] = (
                weighted_geometric(b, extra, 0.20) + blend(b, q, 0.40)
            ) / 2
            print(mode, seed, fold, "V4", round(perf_counter() - start, 2), flush=True)
    rows = []
    for name, probabilities in out.items():
        ci = interval(
            y,
            probabilities.argmax(1),
            out["B"].argmax(1),
            groups,
            config["bootstrap_draws"],
        )
        rows.append(
            {
                "environment": mode,
                "seed": seed,
                "model": name,
                **metrics(y, probabilities),
                "paired_lower": ci[0],
                "paired_upper": ci[1],
            }
        )
        result = pd.DataFrame(probabilities, columns=labels)
        result.insert(0, "prediction", labels[probabilities.argmax(1)])
        result.insert(0, "fold", folds)
        result.insert(0, "id", frame.id)
        result.to_csv(ARTIFACT / f"{name}_{mode}_{seed}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / f"refit_{mode}_{seed}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("topic", "grouped"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    run(args.mode, args.seed)
