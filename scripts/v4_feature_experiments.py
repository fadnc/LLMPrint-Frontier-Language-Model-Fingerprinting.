"""Evaluate independent feature-family ablations and a soft provider hierarchy."""

import time
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.models.classical.smoke import Hierarchy
from llmprint.training.v2 import load_data
from llmprint.v4.fingerprints import fingerprints, pos_sequence
from llmprint.v4.replay import sha256

R = Path("reports/v4")
A = Path("artifacts/v4")


def explained(values, groups):
    """Return unadjusted between-group variance share for each scalar feature."""
    frame = pd.DataFrame(values)
    center = frame.mean().to_numpy()
    levels = frame.groupby(np.asarray(groups))
    numerator = ((levels.mean() - center).pow(2).mul(levels.size(), axis=0)).sum()
    denominator = (frame - center).pow(2).sum()
    return (numerator / denominator.replace(0, np.nan)).fillna(0).to_numpy()


def estimator(name, groups, y, c):
    linear = LogisticRegression(C=c, max_iter=1000)
    if name == "hierarchy":
        return Hierarchy(linear)
    if name in {"svm", "ridge"}:
        inner = list(
            StratifiedGroupKFold(3, shuffle=True, random_state=42).split(y, y, groups)
        )
        base = LinearSVC(C=c) if name == "svm" else RidgeClassifier(alpha=4)
        return CalibratedClassifierCV(base, cv=inner)
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(32,), alpha=0.01, max_iter=160, random_state=42
        )
    return linear


def run():
    start = time.perf_counter()
    cfg = yaml.safe_load(Path("configs/v4/experiments.yaml").read_text())
    feature_cfg = yaml.safe_load(Path("configs/v4/features.yaml").read_text())
    tagger = A / "nltk"
    if sha256(tagger / "tagger.zip") != feature_cfg["pos_sha256"]:
        raise ValueError("NLTK tagger digest mismatch")
    nltk.data.path.insert(0, str(tagger.resolve()))
    frame, folds = load_data()
    labels = np.asarray(MODEL_LABELS)
    y = pd.Index(labels).get_indexer(frame.model)
    provider = frame.model.map(MODEL_TO_PROVIDER)
    topic_by_prompt = (
        pd.read_csv(R / "topic_assignments.csv").set_index("prompt_id").topic_cluster
    )
    topics = frame.prompt_id.map(topic_by_prompt).to_numpy()
    groups = frame.prompt_id.to_numpy()
    base = read_oof(A / "predictions/champion_b_oof.csv", frame, folds)[0]
    values = [fingerprints(text) for text in frame.text]
    records, timings = [], []
    folder = A / "features"
    folder.mkdir(parents=True, exist_ok=True)
    stable = []
    for family in ("length", "style", "statistics", "discourse"):
        fixed = DictVectorizer(sparse=False)
        arr = fixed.fit_transform([r[family] for r in values])
        # This vocabulary is used only for descriptive audit. CV vectors are fit on train.
        for name, author, author_provider, content, prompt in zip(
            fixed.get_feature_names_out(),
            explained(arr, y),
            explained(arr, provider),
            explained(arr, topics),
            explained(arr, groups),
            strict=True,
        ):
            stable.append(
                {
                    "family": family,
                    "feature": name,
                    "model_eta2": author,
                    "provider_eta2": author_provider,
                    "topic_eta2": content,
                    "prompt_eta2": prompt,
                }
            )
    pd.DataFrame(stable).to_csv(R / "feature_stability.csv", index=False)
    syntax = [pos_sequence(text) for text in frame.text]
    pd.DataFrame({"id": frame.id, "pos": syntax}).to_csv(
        folder / "pos_sequences.csv", index=False
    )
    dense = {
        family: [row[family] for row in values]
        for family in ("length", "style", "statistics", "discourse")
    }
    dense["combined"] = [
        {
            f"{family}:{key}": val
            for family in ("style", "statistics", "discourse")
            for key, val in row[family].items()
        }
        for row in values
    ]
    experiments = [
        *(
            (name, name, "logistic")
            for name in (
                "length",
                "style",
                "statistics",
                "discourse",
                "pos",
                "combined",
            )
        ),
        *((name, "combined", name) for name in ("hierarchy", "svm", "ridge", "mlp")),
    ]
    with threadpool_limits(limits=cfg["threads"]):
        for name, family, method in experiments:
            p = np.full_like(base, np.nan)
            for fold in range(5):
                fit, valid = folds != fold, folds == fold
                if family == "pos":
                    vec = TfidfVectorizer(
                        ngram_range=(1, 3), min_df=3, token_pattern=r"(?u)\S+"
                    )
                    tr = vec.fit_transform(np.asarray(syntax)[fit])
                    va = vec.transform(np.asarray(syntax)[valid])
                else:
                    vec = make_pipeline(DictVectorizer(sparse=False), StandardScaler())
                    train = [dense[family][i] for i in np.flatnonzero(fit)]
                    validation = [dense[family][i] for i in np.flatnonzero(valid)]
                    tr, va = vec.fit_transform(train), vec.transform(validation)
                model = estimator(method, groups[fit], y[fit], cfg["classical_c"])
                tick = time.perf_counter()
                model.fit(tr, frame.model[fit])
                order = pd.Index(model.classes_).get_indexer(labels)
                if (order < 0).any():
                    raise ValueError("Missing model class in feature fold")
                p[valid] = model.predict_proba(va)[:, order]
                timings.append(
                    {
                        "candidate": name,
                        "fold": fold,
                        "fit_predict_seconds": time.perf_counter() - tick,
                    }
                )
            for variant, probs in (
                (name, p),
                (f"B_plus_{name}", weighted_geometric(base, p, cfg["blend_weight"])),
            ):
                ci = interval(y, probs.argmax(1), base.argmax(1), groups, 1000)
                records.append(
                    {
                        "candidate": variant,
                        **metrics(y, probs),
                        "paired_delta_lower_95": ci[0],
                        "paired_delta_upper_95": ci[1],
                    }
                )
                out = pd.DataFrame(probs, columns=labels)
                out.insert(0, "prediction", labels[probs.argmax(1)])
                out.insert(0, "fold", folds)
                out.insert(0, "id", frame.id)
                out.to_csv(A / f"predictions/{variant}.csv", index=False)
            print(name, records[-1]["balanced_accuracy"], list(ci), flush=True)
    pd.DataFrame(records).to_csv(R / "ablation_results.csv", index=False)
    pd.DataFrame(timings).to_csv(R / "runtime_benchmarks.csv", index=False)
    print(
        f"Feature experiment wall time: {time.perf_counter() - start:.2f}s", flush=True
    )


if __name__ == "__main__":
    run()
