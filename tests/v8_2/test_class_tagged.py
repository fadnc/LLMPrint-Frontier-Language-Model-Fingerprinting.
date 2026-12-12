import numpy as np
import pytest

from llmprint.v8_2.class_tagged import (
    class_tagged_head_proba,
    replace_class_mass,
    summarize_tag_log_probs,
)


def test_reference_likelihood_feature_shape_and_finiteness() -> None:
    traces = np.arange(4 * 100, dtype=np.float64).reshape(4, 100) / 100.0
    features = summarize_tag_log_probs(traces)
    assert features.shape == (54,)
    assert np.isfinite(features).all()


def test_class_tagged_head_normalizes_rows() -> None:
    head = {
        "mean": np.zeros(54),
        "scale": np.ones(54),
        "coef": np.zeros((4, 54)),
        "intercept": np.array([0.0, 1.0, 2.0, 3.0]),
    }
    probabilities = class_tagged_head_proba(np.zeros((2, 54)), head)
    assert probabilities.shape == (2, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities[:, 3] > probabilities[:, 0]).all()


def test_rejects_prefix_only_or_malformed_traces() -> None:
    with pytest.raises(ValueError):
        summarize_tag_log_probs(np.zeros((3, 5)))
    with pytest.raises(ValueError):
        summarize_tag_log_probs(np.zeros((4, 0)))


def test_conditional_replacement_preserves_provider_mass() -> None:
    p = np.array([[0.1, 0.2, 0.3, 0.4]])
    q = np.array([[0.8, 0.2]])
    output = replace_class_mass(p, [1, 2], q, strength=0.5)
    assert np.allclose(output.sum(axis=1), 1.0)
    assert np.allclose(output[:, [1, 2]].sum(axis=1), p[:, [1, 2]].sum(axis=1))
    assert np.allclose(output, [[0.1, 0.3, 0.2, 0.4]])


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_rejects_invalid_strength(bad: float) -> None:
    with pytest.raises(ValueError):
        replace_class_mass(np.array([[0.5, 0.5]]), [0, 1], np.array([[0.5, 0.5]]), bad)
