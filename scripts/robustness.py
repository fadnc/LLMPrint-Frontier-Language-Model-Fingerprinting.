"""Stress an OOF model with controlled text transformations."""

import argparse
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.inference.smoke import aligned_probabilities


def evaluate(model_name: str) -> None:
    """Use the original fold checkpoints and transform validation passages only."""
    registry = pd.read_csv("experiments/registry.csv")
    run = registry.loc[
        registry.model_name.eq(model_name) & registry.status.eq("completed")
    ].iloc[-1]
    frame = read_passages(Path("data/raw/train.csv"), training=True)
    folds = grouped_folds(frame, int(run.seed))
    transforms = {
        "original": lambda text: text,
        "whitespace": lambda text: re.sub(r"\s+", " ", text).strip(),
        "markdown": lambda text: re.sub(r"(?m)^\s*#{1,6} |[*`_]", "", text),
        "casefold": str.casefold,
        "punctuation_removed": lambda text: "".join(
            char for char in text if not unicodedata.category(char).startswith("P")
        ),
        "first_75_words": lambda text: text[
            : next(
                (
                    match.start()
                    for i, match in enumerate(re.finditer(r"\S+", text))
                    if i == 75
                ),
                len(text),
            )
        ],
        "numbers_normalized": lambda text: re.sub(r"\d+", "0", text),
    }
    predictions = {name: np.empty(len(frame), dtype=object) for name in transforms}
    for fold in range(5):
        path = Path("artifacts/checkpoints") / f"{run.experiment_id}-fold{fold}.joblib"
        estimator = joblib.load(path)["estimator"]
        valid = folds == fold
        for name, transform in transforms.items():
            texts = frame.text[valid].map(transform).tolist()
            probs = aligned_probabilities(estimator, texts)
            predictions[name][valid] = np.asarray(MODEL_LABELS)[probs.argmax(axis=1)]
    scores = pd.Series(
        {
            name: balanced_accuracy_score(frame.model, preds)
            for name, preds in predictions.items()
        },
        name="balanced_accuracy",
    )
    table = scores.to_frame().assign(
        model=model_name, delta=scores - scores["original"]
    )
    table.to_csv("reports/smoke_robustness_results.csv")
    print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    evaluate(parser.parse_args().model)
