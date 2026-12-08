"""Stress fixed V2 recipes by changing the composition of unlabeled batches."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from llmprint.evaluation.smoke import read_oof
from llmprint.evaluation.v2 import CLASSES, aggregate
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.training.v2 import REPORTS, ROOT, load_data


def run(name: str) -> None:
    """Compare complete, missing-peer, and singleton inference conditions."""
    frame, folds = load_data()
    directory = ROOT / "oof_predictions"
    meta = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    arrays = []
    for component in meta["components"]:
        path = (
            next(directory.glob("fused-*.csv"))
            if component == "fused"
            else directory / f"{component}.csv"
        )
        arrays.append(read_oof(path, frame, folds)[0])
    raw = arrays[0] if len(arrays) == 1 else aggregate(arrays, meta["method"])
    raw = raw ** meta.get("rank_power", 1)
    raw /= raw.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(42)
    results = []
    for fraction in (1, 0.65, 0.35):
        true, pred, base = [], [], []
        for fold in range(5):
            valid = np.flatnonzero(folds == fold)
            subset = np.sort(
                rng.choice(valid, size=int(len(valid) * fraction), replace=False)
            )
            vectorizer = topic_vectorizer().fit(frame.text[folds != fold])
            graph = neighborhood(vectorizer.transform(frame.text.iloc[subset]))
            corrected = rerank(raw[subset], graph, meta["strength"])
            true.extend(frame.model.iloc[subset])
            pred.extend(CLASSES[corrected.argmax(axis=1)])
            base.extend(CLASSES[raw[subset].argmax(axis=1)])
        results.append(
            {
                "model": name,
                "retained_fraction": fraction,
                "rows": len(true),
                "balanced_accuracy": balanced_accuracy_score(true, pred),
                "independent_row_baseline": balanced_accuracy_score(true, base),
            }
        )
    scores = pd.DataFrame(results)
    scores.to_csv(REPORTS / "robustness_results.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    run(parser.parse_args().model)
