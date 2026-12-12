"""Tests for causal alignment and padding-safe likelihood features."""

import pytest
import torch

from llmprint.v9.reference_likelihood import (
    FEATURE_NAMES,
    causal_likelihood_features,
    ordered_feature_names,
)


def test_causal_features_are_finite_and_have_fixed_order() -> None:
    logits = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]])
    input_ids = torch.tensor([[0, 1, 2]])
    mask = torch.ones_like(input_ids)
    features = causal_likelihood_features(logits, input_ids, mask)
    assert features.shape == (1, len(FEATURE_NAMES))
    assert torch.isfinite(features).all()
    assert ordered_feature_names() == FEATURE_NAMES


def test_padding_targets_do_not_change_features() -> None:
    short_logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
    short_ids = torch.tensor([[0, 1, 0]])
    short_mask = torch.tensor([[1, 1, 0]])
    padded_logits = torch.cat(
        [short_logits, torch.tensor([[[100.0, -100.0], [-100.0, 100.0]]])], dim=1
    )
    padded_ids = torch.tensor([[0, 1, 0, 0, 1]])
    padded_mask = torch.tensor([[1, 1, 0, 0, 0]])
    short = causal_likelihood_features(short_logits, short_ids, short_mask)
    padded = causal_likelihood_features(padded_logits, padded_ids, padded_mask)
    torch.testing.assert_close(short, padded)


def test_feature_order_rejects_reordering() -> None:
    with pytest.raises(ValueError, match="feature order"):
        ordered_feature_names(tuple(reversed(FEATURE_NAMES)))
