"""Verify fixed budgets, soft correction and nested calibration invariants."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from llmprint.constants import MODEL_LABELS
from llmprint.v6.fingerprinting import correct_google

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from v6_nested import temperature
from v6_train import conditional, fixed_budget


def test_partial_specialist_preserves_uncovered_class_mass() -> None:
    base = np.array([[0.1, 0.25, 0.4, 0.25], [0.3, 0.3, 0.3, 0.1]])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8]])
    result = conditional(base, probabilities, [1, 3], 0.30)
    np.testing.assert_array_equal(result[:, [0, 2]], base[:, [0, 2]])
    np.testing.assert_allclose(result[:, [1, 3]].sum(1), base[:, [1, 3]].sum(1))
    np.testing.assert_array_equal(
        result[1:], conditional(base[1:], probabilities[1:], [1, 3], 0.30)
    )


def test_budget_is_nested_and_prioritizes_prompt_coverage() -> None:
    published = pd.DataFrame(
        {
            "dataset_id": ["a", "a", "b", "b", "a"],
            "model": ["x", "x", "y", "x", "y"],
            "prompt_ancestry_id": [1, 1, 2, 3, 2],
        },
        index=[10, 20, 30, 40, 50],
    )
    first = fixed_budget(published, 3, 117)
    np.testing.assert_array_equal(first, fixed_budget(published, 5, 117)[:3])
    assert published.loc[first, "prompt_ancestry_id"].nunique() == 3


def test_temperature_is_row_normalized_and_order_preserving() -> None:
    p = np.array([[0.9, 0.09, 0.01], [0.1, 0.8, 0.1]])
    q = temperature(p, 1.2)
    np.testing.assert_allclose(q.sum(1), 1.0)
    np.testing.assert_array_equal(q.argmax(1), p.argmax(1))
    np.testing.assert_allclose(temperature(p, 1.0), p)


def test_deployment_gemini_head_preserves_uncovered_labels() -> None:
    base = np.full((2, len(MODEL_LABELS)), 1 / len(MODEL_LABELS))
    x = np.zeros((2, 1536))
    x[0, 0] = 1
    coefficient = np.zeros(768)
    coefficient[0] = 8
    weights = {"google_coef": coefficient, "google_intercept": 0}
    corrected = correct_google(base.copy(), x, weights)
    pair = [
        MODEL_LABELS.index(label) for label in ("gemini-3.6-flash", "gemini-3.8-flash")
    ]
    unaffected = np.setdiff1d(np.arange(len(MODEL_LABELS)), pair)
    np.testing.assert_array_equal(corrected[:, unaffected], base[:, unaffected])
    np.testing.assert_allclose(corrected[:, pair].sum(1), base[:, pair].sum(1))
    assert corrected[0, pair[1]] > corrected[0, pair[0]]
