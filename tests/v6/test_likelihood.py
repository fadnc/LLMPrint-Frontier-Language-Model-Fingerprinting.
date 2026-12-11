"""Checks for probability-mass-safe likelihood fusion."""

import numpy as np
import pytest

from llmprint.v6.likelihood import update_glm_probability_mass


def test_likelihood_fusion_preserves_total_and_glm_mass() -> None:
    base = np.asarray([[0.2, 0.3, 0.1, 0.4], [0.1, 0.2, 0.5, 0.2]])
    specialist = np.asarray([[0.9, 0.1], [0.2, 0.8]])
    indices = np.asarray([1, 3])

    fused = update_glm_probability_mass(base, specialist, indices, 0.6)

    np.testing.assert_allclose(fused.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        fused[:, indices].sum(axis=1), base[:, indices].sum(axis=1)
    )
    np.testing.assert_allclose(fused[:, 0], base[:, 0])
    np.testing.assert_allclose(fused[:, 2], base[:, 2])


def test_zero_blend_returns_base() -> None:
    base = np.asarray([[0.2, 0.3, 0.5]])
    specialist = np.asarray([[0.7, 0.3]])

    fused = update_glm_probability_mass(base, specialist, np.asarray([0, 2]), 0.0)

    np.testing.assert_array_equal(fused, base)


@pytest.mark.parametrize("blend", [-0.1, 1.1])
def test_blend_outside_unit_interval_is_rejected(blend: float) -> None:
    with pytest.raises(ValueError, match="blend"):
        update_glm_probability_mass(
            np.asarray([[0.5, 0.5]]),
            np.asarray([[0.5, 0.5]]),
            np.asarray([0, 1]),
            blend,
        )
