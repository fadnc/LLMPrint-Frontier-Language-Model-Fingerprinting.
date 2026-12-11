"""Tests for V8 class alignment and probability fusion."""

import numpy as np
import pytest

from llmprint.v8.ensemble import (
    align_class_order,
    arithmetic_ensemble,
    geometric_ensemble,
    validate_probabilities,
)

LABELS = ("a", "b", "c")
P1 = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
P2 = np.array([[0.2, 0.7, 0.1], [0.4, 0.1, 0.5]])


def test_align_class_order_reorders_columns():
    aligned = align_class_order(P1[:, ::-1], LABELS[::-1], LABELS)
    np.testing.assert_allclose(aligned, P1)


def test_align_rejects_missing_and_duplicate_classes():
    with pytest.raises(ValueError, match="class sets differ"):
        align_class_order(P1, ("a", "b", "x"), LABELS)
    with pytest.raises(ValueError, match="unique"):
        align_class_order(P1, ("a", "a", "c"), LABELS)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([[0.2, 0.2, 0.2]]),
        np.array([[np.nan, 0.0, 1.0]]),
        np.array([[0.5, -0.1, 0.6]]),
        np.array([0.2, 0.8]),
    ],
)
def test_validate_rejects_invalid_probabilities(invalid):
    with pytest.raises(ValueError):
        validate_probabilities(invalid)


@pytest.mark.parametrize("fusion", [arithmetic_ensemble, geometric_ensemble])
def test_fusion_is_normalized_and_shape_preserving(fusion):
    result = fusion([P1, P2], [1.0, 2.0])
    assert result.shape == P1.shape
    assert np.isfinite(result).all()
    assert np.all(result >= 0)
    np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_fusion_rejects_invalid_weights_or_shape():
    with pytest.raises(ValueError, match="positive"):
        arithmetic_ensemble([P1], [0.0])
    with pytest.raises(ValueError, match="identical shapes"):
        geometric_ensemble([P1, P1[:1]], [1, 1])
