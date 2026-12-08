"""Ordered, batched inference and strict competition submission validation."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import read_passages


def aligned_probabilities(estimator, texts) -> np.ndarray:
    """Return finite probabilities in competition taxonomy order."""
    lookup = {label: i for i, label in enumerate(estimator.classes_)}
    matrix = np.asarray(estimator.predict_proba(texts))[
        :, [lookup[c] for c in MODEL_LABELS]
    ]
    if (
        matrix.shape != (len(texts), len(MODEL_LABELS))
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not np.allclose(matrix.sum(axis=1), 1)
    ):
        raise ValueError("Invalid class probabilities")
    return matrix


class Predictor:
    """Load trusted artifacts and preserve the order of arbitrary text batches."""

    def __init__(self, artifact: Path):
        bundle = joblib.load(artifact)
        if tuple(bundle["labels"]) != MODEL_LABELS:
            raise ValueError("Artifact class order does not match")
        self.models = bundle["models"]

    def predict_proba(self, texts, batch_size: int = 128) -> np.ndarray:
        """Predict probabilities in explicit competition class order."""
        texts = list(texts)
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if not texts:
            return np.empty((0, len(MODEL_LABELS)))
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batches.append(
                sum(
                    aligned_probabilities(model, batch) * weight
                    for model, weight in self.models
                )
            )
        return np.concatenate(batches)

    def predict_batch(self, texts, batch_size: int = 128) -> list[str]:
        """Predict model names in input order."""
        return np.asarray(MODEL_LABELS)[
            self.predict_proba(texts, batch_size).argmax(axis=1)
        ].tolist()

    def predict(self, text: str) -> str:
        """Predict the author of one passage."""
        return self.predict_batch([text])[0]


def validate_submission(submission: pd.DataFrame, test: pd.DataFrame) -> None:
    """Verify exact ordered ID coverage and valid labels."""
    if list(submission) != ["id", "model"] or submission.isna().any().any():
        raise ValueError("Invalid submission schema")
    if submission.id.duplicated().any() or list(submission.id) != list(test.id):
        raise ValueError("Submission IDs do not match test IDs")
    if not submission.model.isin(MODEL_LABELS).all():
        raise ValueError("Invalid submission labels")


def submit(test_path: Path, artifact: Path, output: Path) -> pd.DataFrame:
    """Generate and round-trip validate an offline parquet submission."""
    test = read_passages(test_path)
    predictor = Predictor(artifact)
    submission = pd.DataFrame(
        {"id": test.id, "model": predictor.predict_batch(test.text)}
    )
    validate_submission(submission, test)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output, index=False)
    validate_submission(pd.read_parquet(output), test)
    return submission
