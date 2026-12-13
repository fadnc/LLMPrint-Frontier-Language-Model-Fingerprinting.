"""Probability-safe provider specialist integration helpers."""

from __future__ import annotations

import numpy as np


def mass_preserving_correction(
    base: np.ndarray,
    specialist: np.ndarray,
    class_indices: list[int] | np.ndarray,
    strength: float = 0.30,
    mode: str = "arithmetic",
) -> np.ndarray:
    """Redistribute only selected-class mass using conditional specialist scores.

    Columns outside ``class_indices`` are copied exactly. The selected subset's
    row-wise probability mass is preserved, including for subsets that exclude
    one or more classes from a provider.
    """
    p = np.asarray(base, dtype=np.float64)
    q = np.asarray(specialist, dtype=np.float64)
    idx = np.asarray(class_indices, dtype=np.int64)
    if p.ndim != 2 or q.ndim != 2 or p.shape[0] != q.shape[0]:
        raise ValueError("base and specialist must be aligned two-dimensional arrays")
    if idx.ndim != 1 or len(idx) != q.shape[1] or len(np.unique(idx)) != len(idx):
        raise ValueError("class_indices must uniquely map every specialist column")
    if len(idx) == 0 or idx.min() < 0 or idx.max() >= p.shape[1]:
        raise ValueError("class_indices out of range or empty")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if mode not in {"arithmetic", "geometric"}:
        raise ValueError("mode must be 'arithmetic' or 'geometric'")
    if (
        not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or (p < 0).any()
        or (q < 0).any()
    ):
        raise ValueError("probabilities must be finite and nonnegative")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("base probabilities must sum to one")
    if not np.allclose(q.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("specialist probabilities must sum to one")

    result = p.copy()
    current = p[:, idx]
    mass = current.sum(axis=1, keepdims=True)
    conditional = np.divide(current, mass, out=np.zeros_like(current), where=mass > 0)
    if mode == "arithmetic":
        revised = (1.0 - strength) * conditional + strength * q
    else:
        eps = np.finfo(np.float64).tiny
        log_mix = (1.0 - strength) * np.log(np.clip(conditional, eps, 1.0))
        log_mix += strength * np.log(np.clip(q, eps, 1.0))
        log_mix -= log_mix.max(axis=1, keepdims=True)
        revised = np.exp(log_mix)
        revised /= revised.sum(axis=1, keepdims=True)
    result[:, idx] = mass * revised
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-10):
        raise ArithmeticError("correction failed probability normalization")
    outside = np.ones(p.shape[1], dtype=bool)
    outside[idx] = False
    np.testing.assert_array_equal(result[:, outside], p[:, outside])
    np.testing.assert_allclose(result[:, idx].sum(axis=1), mass[:, 0], atol=1e-12)
    return result
