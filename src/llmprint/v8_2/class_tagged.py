"""Numerical helpers for class-conditioned likelihood specialists.

This module implements only feature aggregation and conditional probability
replacement. It does not load or redistribute third-party model weights.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def class_tagged_head_proba(features: np.ndarray, head: dict[str, object]) -> np.ndarray:
    """Apply the published four-class affine head with stable softmax."""
    x = np.asarray(features, dtype=np.float64)
    mean = np.asarray(head["mean"], dtype=np.float64)
    scale = np.asarray(head["scale"], dtype=np.float64)
    coef = np.asarray(head["coef"], dtype=np.float64)
    intercept = np.asarray(head["intercept"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 54:
        raise ValueError("features must have shape (rows, 54)")
    if mean.shape != (54,) or scale.shape != (54,) or coef.shape != (4, 54) or intercept.shape != (4,):
        raise ValueError("head parameters have incompatible dimensions")
    if not all(np.isfinite(a).all() for a in (x, mean, scale, coef, intercept)) or (scale == 0).any():
        raise ValueError("head parameters and features must be finite; scales must be nonzero")
    logits = ((x - mean) / scale) @ coef.T + intercept
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def summarize_tag_log_probs(log_probs: np.ndarray) -> np.ndarray:
    """Build the reference 54-feature vector from four tag-conditioned traces.

    Args:
        log_probs: Float array shaped ``(4, tokens)``. Each column must refer
            to the same passage token under all four class tags. Prefix tokens
            and padding must already have been excluded by the caller.

    Returns:
        A finite float64 vector of length 54.
    """
    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 4:
        raise ValueError("log_probs must have shape (4, token_count)")
    if values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("log_probs must contain finite values for at least one token")

    centered = values - values.mean(axis=0, keepdims=True)
    token_count = centered.shape[1]
    winners = centered.argmax(axis=0)
    features: list[float] = []
    for class_index in range(4):
        trace = centered[class_index]
        features.extend(
            [
                float(trace.mean()),
                float(trace.std()),
                *np.percentile(trace, [10, 25, 50, 75, 90]).astype(float).tolist(),
                float(trace[: min(16, token_count)].mean()),
                float(trace[: min(32, token_count)].mean()),
                float(trace[: min(64, token_count)].mean()),
                float(trace[token_count // 2 :].mean()),
                float((winners == class_index).mean()),
            ]
        )
    for first, second in combinations(range(4), 2):
        difference = values[first] - values[second]
        scale = difference.std() / np.sqrt(token_count) + 1e-6
        features.append(float(difference.mean() / scale))

    result = np.asarray(features, dtype=np.float64)
    if result.shape != (54,) or not np.isfinite(result).all():
        raise ValueError("feature construction produced an invalid 54-feature vector")
    return result


def replace_class_mass(
    probabilities: np.ndarray,
    class_indices: list[int] | tuple[int, ...],
    conditional_probabilities: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Redistribute selected classes' existing mass without changing it.

    The operation changes only the within-subset distribution. It cannot
    increase the provider's total probability mass.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    q = np.asarray(conditional_probabilities, dtype=np.float64)
    indices = np.asarray(class_indices, dtype=np.int64)
    if p.ndim != 2 or q.shape != (p.shape[0], len(indices)):
        raise ValueError("probability arrays have incompatible shapes")
    if len(indices) < 2 or len(np.unique(indices)) != len(indices):
        raise ValueError("class_indices must contain at least two unique entries")
    if indices.min() < 0 or indices.max() >= p.shape[1]:
        raise ValueError("class index is out of range")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or (p < 0).any() or (q < 0).any():
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("input rows must sum to one")
    if not np.allclose(q.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("conditional rows must sum to one")

    result = p.copy()
    before = p[:, indices].sum(axis=1)
    old_conditional = np.divide(
        p[:, indices], before[:, None], out=np.zeros_like(q), where=before[:, None] > 0
    )
    updated = (1.0 - strength) * old_conditional + strength * q
    result[:, indices] = before[:, None] * updated
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-5):
        raise ArithmeticError("mass-preserving replacement changed row sums")
    if not np.allclose(result[:, indices].sum(axis=1), before, atol=1e-10):
        raise ArithmeticError("mass-preserving replacement changed selected-class mass")
    return result
