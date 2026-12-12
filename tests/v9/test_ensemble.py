"""Tests for V9 class alignment and probability fusion."""

import numpy as np
import pytest

from llmprint.v9.ensemble import align_probabilities, arithmetic_blend


def test_align_probabilities_reorders_canonical_classes() -> None:
    source = ["b", "a"]
    matrix = np.array([[0.8, 0.2]])
    aligned = align_probabilities(matrix, source, ["a", "b"])
    np.testing.assert_allclose(aligned, [[0.2, 0.8]])


def test_arithmetic_blend_uses_fixed_v9a_weights() -> None:
    left = np.array([[1.0, 0.0]])
    right = np.array([[0.0, 1.0]])
    result = arithmetic_blend(left, right)
    np.testing.assert_allclose(result, [[0.8, 0.2]])


def test_arithmetic_blend_rejects_invalid_rows() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        arithmetic_blend(np.array([[0.1, 0.1]]), np.array([[0.8, 0.2]]))
