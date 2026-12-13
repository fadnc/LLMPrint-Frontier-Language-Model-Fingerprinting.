"""Invariants for provider specialist probability corrections."""

import numpy as np
import pytest

from llmprint.v11.specialists import mass_preserving_correction


def test_subset_mass_preserved_and_unrelated_classes_unchanged():
    base = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    specialist = np.array([[0.8, 0.2], [0.1, 0.9]])
    out = mass_preserving_correction(base, specialist, [1, 3], 0.3)
    np.testing.assert_allclose(out[:, [1, 3]].sum(1), base[:, [1, 3]].sum(1))
    np.testing.assert_array_equal(out[:, [0, 2]], base[:, [0, 2]])
    np.testing.assert_allclose(out.sum(1), 1.0)


@pytest.mark.parametrize(
    "base,specialist,indices,strength",
    [
        (np.array([[0.2, 0.8]]), np.array([[0.2, 0.8]]), [0, 1], 1.2),
        (np.array([[0.2, 0.7]]), np.array([[0.2, 0.8]]), [0, 1], 0.3),
        (np.array([[0.2, 0.8]]), np.array([[0.2, 0.8]]), [0], 0.3),
    ],
)
def test_invalid_inputs_rejected(base, specialist, indices, strength):
    with pytest.raises(ValueError):
        mass_preserving_correction(base, specialist, indices, strength)
