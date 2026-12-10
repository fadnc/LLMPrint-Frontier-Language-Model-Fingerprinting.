"""Compare source mixing strategies on fixed official Claude validation folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from threadpoolctl import threadpool_limits

from llmprint.data.v2 import normalized
from llmprint.training.v2 import load_data

REPORT = Path("reports/v4")


def learner():
    return SGDClassifier(loss="log_loss", alpha=0.0003, max_iter=100, random_state=42)


def run():
    frame, folds = load_data()
    corpus = pd.read_parquet("artifacts/v3_1a/claude_screened.parquet")
    classes = np.sort(corpus.model.unique())
    official = frame.model.isin(classes)
    frame, folds = frame.loc[official].reset_index(drop=True), folds[official]
    sizes = corpus.groupby("ancestry").model.nunique()
    selected = sizes[sizes == len(classes)].sample(n=300, random_state=42).index
    external = corpus[corpus.ancestry.isin(selected)]
    if set(external.text.map(normalized)) & set(frame.text.map(normalized)):
        raise ValueError("Cross-source duplicate detected")
    vectorizer = HashingVectorizer(
        n_features=2**16, ngram_range=(1, 2), dtype=np.float32
    )
    x = vectorizer.transform(frame.text)
    xe = vectorizer.transform(external.text)
    y, ye = frame.model.to_numpy(), external.model.to_numpy()
    participants = {
        name: np.empty((len(y), len(classes)))
        for name in (
            "official_only",
            "external_only",
            "naive_pool",
            "source_balanced",
            "pretrain_adapt",
        )
    }
    with threadpool_limits(limits=2):
        external_model = learner().fit(xe, ye)
        for fold in range(5):
            valid = folds == fold
            tr, labels = x[~valid], y[~valid]
            pooled = vstack((tr, xe), format="csr")
            mixed = np.r_[labels, ye]
            weights = np.r_[
                np.ones(len(labels)), np.full(len(ye), len(labels) / len(ye))
            ]
            adapted = learner().fit(xe, ye)
            for _ in range(5):
                adapted.partial_fit(tr, labels, classes=classes)
            models = {
                "official_only": learner().fit(tr, labels),
                "external_only": external_model,
                "naive_pool": learner().fit(pooled, mixed),
                "source_balanced": learner().fit(pooled, mixed, sample_weight=weights),
                "pretrain_adapt": adapted,
            }
            for name, model in models.items():
                participants[name][valid] = model.predict_proba(x[valid])
    rows = []
    for name, p in participants.items():
        p /= p.sum(1, keepdims=True)
        pred = classes[p.argmax(1)]
        rows.append(
            {
                "candidate": name,
                "official_validation_rows": len(y),
                "external_source_rows": len(ye) if name != "official_only" else 0,
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "macro_f1": f1_score(y, pred, average="macro"),
                "log_loss": log_loss(y, p, labels=classes),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "source_adaptation.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
