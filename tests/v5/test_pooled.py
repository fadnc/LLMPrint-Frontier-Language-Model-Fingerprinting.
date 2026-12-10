"""Test that the candidate correction is row independent and mass preserving."""

import numpy as np
import pytest

from llmprint.v5.pooled import CLAUDE_COLUMNS, correct


def test_correction_preserves_provider_mass_and_other_labels():
    rng = np.random.default_rng(11)
    base = rng.dirichlet(np.ones(18), size=4)
    conditional = rng.dirichlet(np.ones(5), size=4)
    result = correct(base, conditional)
    outside = np.setdiff1d(np.arange(base.shape[1]), CLAUDE_COLUMNS)
    np.testing.assert_array_equal(result[:, outside], base[:, outside])
    np.testing.assert_allclose(
        result[:, CLAUDE_COLUMNS].sum(1), base[:, CLAUDE_COLUMNS].sum(1)
    )
    np.testing.assert_allclose(result.sum(1), 1)
    np.testing.assert_array_equal(result[1:2], correct(base[1:2], conditional[1:2]))


def test_invalid_specialist_distribution_is_rejected():
    with pytest.raises(ValueError, match="Invalid specialist distribution"):
        correct(np.full((1, 18), 1 / 18), np.zeros((1, 5)))
