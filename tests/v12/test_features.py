"""Numerical and masking tests for V12 frozen-reader features."""

import pytest
import torch

from llmprint.v12.features import (
    LIKELIHOOD_FEATURE_NAMES,
    causal_token_statistics,
    pool_hidden_state,
    selected_layer_ids,
    validate_feature_schema,
)


def test_selected_layer_ids_cover_model_depth() -> None:
    assert selected_layer_ids(36) == (1, 6, 11, 16, 21, 26, 31, 36)


def test_pooling_ignores_left_and_right_padding() -> None:
    hidden = torch.tensor(
        [[[0.0], [2.0], [4.0], [0.0]], [[2.0], [4.0], [0.0], [0.0]]]
    )
    masks = torch.tensor([[0, 1, 1, 0], [1, 1, 0, 0]])
    pooled = pool_hidden_state(hidden, masks)
    assert pooled.shape == (2, 4, 1)
    torch.testing.assert_close(pooled[:, 0, 0], torch.tensor([3.0, 3.0]))
    torch.testing.assert_close(pooled[:, 1, 0], torch.tensor([4.0, 4.0]))


def test_causal_statistics_exclude_padding_and_have_stable_schema() -> None:
    # The final position is padding; only input_ids[1] is scored.
    logits = torch.tensor([[[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    tokens = torch.tensor([[1, 0, 2]])
    mask = torch.tensor([[1, 1, 0]])
    result = causal_token_statistics(logits, tokens, mask, [4], [False], 2)
    assert result.shape == (1, len(LIKELIHOOD_FEATURE_NAMES))
    assert result[0, -3].item() == 1.0
    assert result[0, -2].item() == 4.0
    assert torch.isfinite(result).all()


def test_feature_schema_rejects_reordered_features() -> None:
    validate_feature_schema(LIKELIHOOD_FEATURE_NAMES, len(LIKELIHOOD_FEATURE_NAMES))
    with pytest.raises(ValueError):
        validate_feature_schema(tuple(reversed(LIKELIHOOD_FEATURE_NAMES)), 31)

