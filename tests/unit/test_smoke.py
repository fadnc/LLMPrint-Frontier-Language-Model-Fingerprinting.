"""Smoke workflow tests without network or competition downloads."""

import joblib
import numpy as np
import pandas as pd
import pytest

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.features.stylometry import features, raw_char_grams, structure
from llmprint.inference.smoke import (
    Predictor,
    aligned_probabilities,
    submit,
    validate_submission,
)
from llmprint.models.classical.smoke import build


@pytest.fixture
def training():
    return pd.DataFrame(
        [
            (f"{group}-{label}", str(group), f"{label} and an example — # text.", label)
            for group in range(10)
            for label in MODEL_LABELS
        ],
        columns=["id", "prompt_id", "text", "model"],
    )


def test_schema_and_groups(tmp_path, training):
    assert len(MODEL_LABELS) == 18
    assert set(MODEL_TO_PROVIDER.values()) == set(PROVIDERS) and len(PROVIDERS) == 6
    path = tmp_path / "train.csv"
    training.to_csv(path, index=False)
    frame = read_passages(path, training=True)
    folds = grouped_folds(frame)
    assert np.array_equal(folds, grouped_folds(frame))
    assert (np.bincount(folds) > 0).all()
    for fold in range(5):
        assert set(frame.loc[folds == fold, "model"]) == set(MODEL_LABELS)
        assert not set(frame.loc[folds == fold, "prompt_id"]) & set(
            frame.loc[folds != fold, "prompt_id"]
        )
    frame.loc[0, "id"] = frame.id.iloc[1]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate IDs"):
        read_passages(path, training=True)


def test_stylometry():
    empty = features("")
    sample = features("# Title —\n\n$x^2$ and it’s fine.\t🙂")
    assert set(empty) == set(sample)
    assert np.isfinite(list(empty.values())).all()
    assert sample["punct_—"] > 0 and sample["format_math"] > 0
    assert "  " in list(raw_char_grams("x  y", 2, 2))
    assert structure("# 123 cats\n") == "# 0 W\n"


def test_oof_and_round_trip(training, tmp_path):
    folds = grouped_folds(training)
    oof = np.full((len(training), len(MODEL_LABELS)), np.nan)
    for fold in range(5):
        valid = folds == fold
        estimator = build("word", 42, 1).fit(
            training.text[~valid], training.model[~valid]
        )
        oof[valid] = aligned_probabilities(estimator, training.text[valid])
    assert np.isfinite(oof).all()
    np.testing.assert_allclose(oof.sum(axis=1), 1)
    path = tmp_path / "model.joblib"
    joblib.dump({"labels": MODEL_LABELS, "models": [(estimator, 1)]}, path)
    predictor = Predictor(path)
    texts = training.text.iloc[:17].tolist()
    np.testing.assert_allclose(
        predictor.predict_proba(texts, 3), predictor.predict_proba(texts)
    )
    assert predictor.predict_batch([]) == []
    assert predictor.predict("") in MODEL_LABELS
    test = pd.DataFrame({"id": ["002", "001"], "text": texts[:2]})
    test_path = tmp_path / "test.csv"
    test.to_csv(test_path, index=False)
    output = tmp_path / "submission.parquet"
    result = submit(test_path, path, output)
    pd.testing.assert_frame_equal(result, pd.read_parquet(output))
    with pytest.raises(ValueError, match="IDs"):
        validate_submission(result.assign(id=["002", "002"]), test)
    with pytest.raises(ValueError, match="labels"):
        validate_submission(result.assign(model="unknown"), test)
