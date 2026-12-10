"""Refit pinned B estimators on held-out topic clusters with fold-local transforms."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import metrics

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.inference.deploy_v22 import geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data

ROOT = Path("artifacts/v4")
REPORT = Path("reports/v4")
V22 = Path("artifacts/v2_2")


def run(mode, seed):
    frame, _ = load_data()
    groups = frame.prompt_id.to_numpy()
    if mode == "topic":
        table = pd.read_csv(REPORT / "topic_assignments.csv").set_index("prompt_id")
        folds = frame.prompt_id.map(table.topic_cluster).to_numpy()
    else:
        folds = grouped_folds(frame, seed)
    classes = np.asarray(MODEL_LABELS)
    labels = pd.Index(classes).get_indexer(frame.model)
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], frame.id)
        vectors = cache["vectors"]
    paths = {
        name: V22 / f"{shard}_release/1.7.1/{name}.joblib"
        for name, shard in (
            ("fused", "lexical"),
            ("lexical", "lexical"),
            ("lusr", "neural"),
        )
    }
    params = {name: clone(joblib.load(path)) for name, path in paths.items()}
    models_dir = ROOT / "predictions"
    models_dir.mkdir(parents=True, exist_ok=True)
    out = np.empty((len(frame), len(classes)))
    features = {}
    for name in ("luar", "distilgpt2"):
        path = ROOT / f"embeddings/{name}.npz"
        if path.is_file():
            with np.load(path) as stored:
                np.testing.assert_array_equal(stored["ids"], frame.id)
                features[name] = stored["vectors"]
    candidates = {name: np.empty_like(out) for name in features}
    elapsed = []
    cfg = yaml.safe_load(Path("configs/v4/evaluation.yaml").read_text())
    with threadpool_limits(limits=min(2, cfg["threads"])):
        for fold in np.unique(folds):
            train, valid = folds != fold, folds == fold
            if groups[valid].size == 0 or set(groups[valid]) & set(groups[train]):
                raise ValueError("Invalid B refit split")
            if len(np.unique(labels[valid])) != len(classes):
                raise ValueError("Held-out environment lacks class coverage")
            tick = perf_counter()
            pieces = []
            for name, template in params.items():
                x = vectors if name == "lusr" else frame.text.to_numpy()
                estimator = clone(template).fit(x[train], frame.model[train])
                pieces.append(aligned_probabilities(estimator, x[valid]))
                print(
                    mode, seed, fold, name, f"{perf_counter() - tick:.1f}s", flush=True
                )
            out[valid] = geometric(pieces)
            for name, data in features.items():
                probe = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
                ).fit(data[train], frame.model[train])
                candidates[name][valid] = weighted_geometric(
                    out[valid], aligned_probabilities(probe, data[valid]), 0.20
                )
            elapsed.append(perf_counter() - tick)
    prediction = pd.DataFrame(out, columns=classes)
    prediction.insert(0, "prediction", classes[out.argmax(1)])
    prediction.insert(0, "fold", folds)
    prediction.insert(0, "id", frame.id)
    prediction.to_csv(models_dir / f"b_{mode}_{seed}.csv", index=False)
    results = [{**metrics(labels, out), "fold": "pooled", "seconds": sum(elapsed)}]
    for fold, duration in zip(np.unique(folds), elapsed, strict=True):
        val = folds == fold
        results.append(
            {**metrics(labels[val], out[val]), "fold": int(fold), "seconds": duration}
        )
    pd.DataFrame(results).to_csv(REPORT / f"b_{mode}_{seed}.csv", index=False)
    comparisons = [{"candidate": "B_refit", **metrics(labels, out)}]
    for name, p in candidates.items():
        comparisons.append({"candidate": f"B_plus_{name}", **metrics(labels, p)})
    pd.DataFrame(comparisons).to_csv(
        REPORT / f"b_{mode}_{seed}_encoder_comparison.csv", index=False
    )
    print(json.dumps(results[0]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("topic", "repeated"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.mode, args.seed)
