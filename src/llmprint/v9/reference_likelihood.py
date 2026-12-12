"""Causal likelihood summaries for frozen reference language models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

FEATURE_NAMES = (
    "mean_nll",
    "std_nll",
    "min_nll",
    "max_nll",
    "nll_q10",
    "nll_q25",
    "nll_q50",
    "nll_q75",
    "nll_q90",
    "first_quarter_mean_nll",
    "last_quarter_mean_nll",
    "mean_entropy",
    "mean_log_rank",
    "mean_top_token_probability",
)


def causal_likelihood_features(
    logits: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor,
) -> Tensor:
    """Summarize next-token statistics, excluding the first token and padding.

    `logits[:, t]` predicts `input_ids[:, t + 1]`; the attention mask is shifted
    with the target IDs so padded targets never enter any statistic.
    """
    if logits.ndim != 3 or input_ids.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("Expected [batch, time, vocab] logits and [batch, time] ids/mask")
    if logits.shape[:2] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Logit, token, and mask dimensions must align")
    if logits.shape[1] < 2:
        raise ValueError("At least two input tokens are required for causal scoring")

    next_logits = logits[:, :-1, :].float()
    target_ids = input_ids[:, 1:].long()
    valid = attention_mask[:, 1:].bool()
    if (valid.sum(dim=1) == 0).any():
        raise ValueError("Every passage must contain at least one scored token")

    log_normalizer = torch.logsumexp(next_logits, dim=-1)
    target_logits = next_logits.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    token_nll = log_normalizer - target_logits
    probabilities = torch.softmax(next_logits, dim=-1)
    token_entropy = log_normalizer - (probabilities * next_logits).sum(dim=-1)
    rank = (next_logits > target_logits.unsqueeze(-1)).sum(dim=-1).to(torch.float32) + 1
    top_probability = probabilities.max(dim=-1).values

    rows: list[Tensor] = []
    for row in range(input_ids.shape[0]):
        nll = token_nll[row, valid[row]]
        entropy = token_entropy[row, valid[row]]
        log_rank = rank[row, valid[row]].log()
        top_prob = top_probability[row, valid[row]]
        count = nll.numel()
        first_end = max(1, (count + 3) // 4)
        last_start = max(0, count - first_end)
        quantiles = torch.quantile(
            nll, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], device=nll.device)
        )
        values = [
            nll.mean(),
            nll.std(unbiased=False),
            nll.min(),
            nll.max(),
            *quantiles.unbind(),
            nll[:first_end].mean(),
            nll[last_start:].mean(),
            entropy.mean(),
            log_rank.mean(),
            top_prob.mean(),
        ]
        rows.append(torch.stack(values))
    return torch.stack(rows)


def ordered_feature_names(names: Sequence[str] = FEATURE_NAMES) -> tuple[str, ...]:
    """Return a validated immutable feature order for caches and model metadata."""
    result = tuple(names)
    if result != FEATURE_NAMES:
        raise ValueError("Unexpected reference-likelihood feature order")
    return result
