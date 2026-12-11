"""Probability validation, class alignment, and fixed-weight ensemble methods."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def validate_probabilities(
    probabilities: NDArray[np.floating], *, atol: float = 1e-5
) -> FloatArray:
    """Return float64 probabilities after validating shape-independent invariants."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("probabilities must be a non-empty 2D matrix")
    if not np.isfinite(values).all():
        raise ValueError("probabilities contain non-finite values")
    if (values < 0).any():
        raise ValueError("probabilities must be non-negative")
    if not np.allclose(values.sum(axis=1), 1.0, atol=atol, rtol=0.0):
        raise ValueError("each probability row must sum to one")
    return values


def align_class_order(
    probabilities: NDArray[np.floating],
    source_labels: Sequence[str],
    target_labels: Sequence[str],
) -> FloatArray:
    """Reorder columns by label and reject missing, extra, or duplicate labels."""
    values = validate_probabilities(probabilities)
    source = list(source_labels)
    target = list(target_labels)
    if len(source) != values.shape[1]:
        raise ValueError("source label count does not match probability columns")
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise ValueError("class labels must be unique")
    if set(source) != set(target):
        missing = sorted(set(target) - set(source))
        extra = sorted(set(source) - set(target))
        raise ValueError(f"class sets differ; missing={missing}, extra={extra}")
    return values[:, [source.index(label) for label in target]]


def _stack_and_weights(
    probabilities: Sequence[NDArray[np.floating]], weights: Sequence[float]
) -> tuple[NDArray[np.float64], FloatArray]:
    if not probabilities or len(probabilities) != len(weights):
        raise ValueError("provide one non-empty weight per probability matrix")
    matrices = [validate_probabilities(item) for item in probabilities]
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("all probability matrices must have identical shapes")
    weight_array = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weight_array).all() or (weight_array < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if weight_array.sum() <= 0:
        raise ValueError("at least one weight must be positive")
    weight_array /= weight_array.sum()
    return np.stack(matrices), weight_array


def arithmetic_ensemble(
    probabilities: Sequence[NDArray[np.floating]], weights: Sequence[float]
) -> FloatArray:
    """Blend class probabilities using a normalized weighted arithmetic mean."""
    matrices, normalized = _stack_and_weights(probabilities, weights)
    result = np.einsum("m,mnc->nc", normalized, matrices)
    return result / result.sum(axis=1, keepdims=True)


def geometric_ensemble(
    probabilities: Sequence[NDArray[np.floating]],
    weights: Sequence[float],
    *,
    eps: float = 1e-12,
) -> FloatArray:
    """Blend probabilities as a normalized weighted geometric mean."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number")
    matrices, normalized = _stack_and_weights(probabilities, weights)
    log_values = np.log(np.clip(matrices, eps, 1.0))
    scores = np.einsum("m,mnc->nc", normalized, log_values)
    scores -= scores.max(axis=1, keepdims=True)
    result = np.exp(scores)
    return result / result.sum(axis=1, keepdims=True)
