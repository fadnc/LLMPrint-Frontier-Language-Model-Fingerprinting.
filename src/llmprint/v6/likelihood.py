"""Utilities for integrating conditional GLM likelihood specialists."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def update_glm_probability_mass(
    base: NDArray[np.floating],
    specialist: NDArray[np.floating],
    class_indices: NDArray[np.integer],
    blend: float,
) -> NDArray[np.float64]:
    """Redistribute existing GLM class mass using a conditional specialist.

    The total probability assigned to the GLM classes is preserved for every
    row. `blend=0` returns the original distribution and `blend=1` applies the
    specialist fully within the GLM pair.
    """
    probabilities = np.asarray(base, dtype=np.float64)
    conditional = np.asarray(specialist, dtype=np.float64)
    indices = np.asarray(class_indices, dtype=np.int64)
    if probabilities.ndim != 2 or conditional.ndim != 2:
        raise ValueError("Base and specialist probabilities must be 2D arrays")
    if probabilities.shape[0] != conditional.shape[0]:
        raise ValueError("Base and specialist row counts differ")
    if len(indices) != conditional.shape[1] or len(np.unique(indices)) != len(indices):
        raise ValueError("Specialist classes do not match unique class indices")
    if (
        indices.size == 0
        or indices.min() < 0
        or indices.max() >= probabilities.shape[1]
    ):
        raise ValueError("Specialist class index is outside the base distribution")
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be between 0 and 1")
    if not np.isfinite(probabilities).all() or not np.isfinite(conditional).all():
        raise ValueError("Probabilities must be finite")
    if (probabilities < 0).any() or (conditional < 0).any():
        raise ValueError("Probabilities cannot be negative")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-7)
    np.testing.assert_allclose(conditional.sum(axis=1), 1.0, atol=1e-7)

    result = probabilities.copy()
    mass = result[:, indices].sum(axis=1)
    result[:, indices] = (1.0 - blend) * result[:, indices] + (
        blend * mass[:, None] * conditional
    )
    np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(result[:, indices].sum(axis=1), mass, atol=1e-10)
    return result
