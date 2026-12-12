"""Class alignment and fixed probability fusion for V9 readers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def validate_probabilities(
    probabilities: NDArray[np.floating],
    *,
    rows: int | None = None,
    classes: int | None = None,
    atol: float = 1e-5,
) -> NDArray[np.float64]:
    """Validate and return a float64 row-normalized probability matrix."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Probabilities must be a two-dimensional matrix")
    if rows is not None and matrix.shape[0] != rows:
        raise ValueError(f"Expected {rows} rows, got {matrix.shape[0]}")
    if classes is not None and matrix.shape[1] != classes:
        raise ValueError(f"Expected {classes} classes, got {matrix.shape[1]}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Probabilities must be finite and nonnegative")
    sums = matrix.sum(axis=1)
    if (sums <= 0).any() or not np.allclose(sums, 1.0, atol=atol, rtol=0):
        raise ValueError("Each probability row must sum to one")
    return matrix / sums[:, None]


def align_probabilities(
    probabilities: NDArray[np.floating],
    source_labels: Sequence[str],
    target_labels: Sequence[str],
) -> NDArray[np.float64]:
    """Reorder columns into the target taxonomy, rejecting missing/extra labels."""
    if len(set(source_labels)) != len(source_labels):
        raise ValueError("Source class labels must be unique")
    if len(set(target_labels)) != len(target_labels):
        raise ValueError("Target class labels must be unique")
    if set(source_labels) != set(target_labels):
        raise ValueError("Source and target taxonomies differ")
    matrix = validate_probabilities(probabilities, classes=len(source_labels))
    indices = [source_labels.index(label) for label in target_labels]
    return matrix[:, indices]


def arithmetic_blend(
    v7_probabilities: NDArray[np.floating],
    atlas_probabilities: NDArray[np.floating],
    *,
    v7_weight: float = 0.8,
    atlas_weight: float = 0.2,
) -> NDArray[np.float64]:
    """Apply the predefined V9-A arithmetic blend and normalize each row."""
    if min(v7_weight, atlas_weight) < 0:
        raise ValueError("Blend weights must be nonnegative")
    weight_sum = v7_weight + atlas_weight
    if weight_sum <= 0:
        raise ValueError("At least one blend weight must be positive")
    v7 = validate_probabilities(v7_probabilities)
    atlas = validate_probabilities(atlas_probabilities)
    if v7.shape != atlas.shape:
        raise ValueError("Reader probability matrices must have identical shapes")
    result = (v7_weight * v7 + atlas_weight * atlas) / weight_sum
    return result / result.sum(axis=1, keepdims=True)
