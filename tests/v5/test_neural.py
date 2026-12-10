"""Regression checks for V5's low-rank adaptation primitive."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from llmprint.v5.neural import LowRankLinear


def test_lora_preserves_frozen_output_and_only_trains_adapter():
    linear = torch.nn.Linear(5, 3).requires_grad_(False)
    model = LowRankLinear(linear, rank=2)
    x = torch.randn(7, 5)
    torch.testing.assert_close(model(x), linear(x), rtol=0, atol=0)
    model(x).square().mean().backward()
    assert model.linear.weight.grad is None
    assert model.up.weight.grad.abs().sum() > 0
    assert model.down.weight.grad is not None
    assert model.down.weight.grad.abs().sum() == 0
