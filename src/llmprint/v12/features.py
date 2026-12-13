"""Pooling and token-statistic functions for frozen causal model probes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor


def selected_layer_ids(num_hidden_layers: int, count: int = 8) -> tuple[int, ...]:
    """Return approximately uniform 1-based transformer layer numbers."""
    if num_hidden_layers < 1 or count < 2 or count > num_hidden_layers:
        raise ValueError("Require 1 <= layers and 2 <= count <= layers")
    result = np.rint(np.linspace(1, num_hidden_layers, count)).astype(int)
    if len(np.unique(result)) != count:
        raise ValueError("Selected layer indices are not unique")
    return tuple(int(value) for value in result)


def pool_hidden_state(hidden: Tensor, attention_mask: Tensor) -> Tensor:
    """Pool one hidden-state tensor as mean, last, beginning, and ending vectors.

    The attention mask, rather than the padding token ID, defines valid tokens.
    Padding can therefore be either left- or right-sided.
    """
    if hidden.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("Expected hidden [batch,time,width] and mask [batch,time]")
    if hidden.shape[:2] != attention_mask.shape:
        raise ValueError("Hidden and attention mask shapes do not align")
    mask = attention_mask.to(device=hidden.device, dtype=torch.bool)
    lengths = mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Every sequence must contain a nonpadding token")
    values = hidden.float()
    weights = mask.unsqueeze(-1).to(values.dtype)
    mean = (values * weights).sum(dim=1) / lengths.unsqueeze(-1)

    positions = torch.arange(hidden.shape[1], device=hidden.device).expand_as(mask)
    last_positions = positions.masked_fill(~mask, -1).max(dim=1).values
    last = values[torch.arange(len(values), device=hidden.device), last_positions]

    ranks = mask.long().cumsum(dim=1) - 1
    quarter = torch.div(lengths + 3, 4, rounding_mode="floor").clamp(min=1)
    begin_mask = mask & (ranks < quarter.unsqueeze(1))
    end_mask = mask & (ranks >= (lengths - quarter).unsqueeze(1))
    begin = (values * begin_mask.unsqueeze(-1)).sum(1) / quarter.unsqueeze(-1)
    end = (values * end_mask.unsqueeze(-1)).sum(1) / quarter.unsqueeze(-1)
    return torch.stack((mean, last, begin, end), dim=1)


LIKELIHOOD_FEATURE_NAMES = (
    "mean_nll",
    "std_nll",
    "min_nll",
    "max_nll",
    "nll_q05",
    "nll_q10",
    "nll_q25",
    "nll_q50",
    "nll_q75",
    "nll_q90",
    "nll_q95",
    "first_quarter_mean_nll",
    "last_quarter_mean_nll",
    "mean_nll_per_utf8_byte",
    "mean_entropy",
    "std_entropy",
    "entropy_q10",
    "entropy_q50",
    "entropy_q90",
    "high_entropy_quartile_mean_nll",
    "low_entropy_quartile_mean_nll",
    "mean_log_observed_token_rank",
    "median_log_observed_token_rank",
    "top1_probability_mean",
    "observed_rank_top1_rate",
    "observed_rank_top5_rate",
    "observed_rank_top10_rate",
    "observed_rank_top100_rate",
    "scored_token_count",
    "utf8_byte_count",
    "was_truncated",
)

LIKELIHOOD_MODEL_FEATURES = LIKELIHOOD_FEATURE_NAMES[:-3]


def causal_token_statistics(
    logits: Tensor,
    input_ids: Tensor,
    attention_mask: Tensor,
    utf8_byte_counts: Sequence[int],
    was_truncated: Sequence[bool],
    vocab_chunk_size: int = 8192,
) -> Tensor:
    """Compute shifted causal NLL, entropy, and token-rank passage summaries.

    Full-vocabulary probability tensors are never retained. Entropy and observed
    token rank are accumulated over bounded vocabulary chunks in float32.
    ``logits[:, t]`` scores ``input_ids[:, t + 1]``; the target attention mask
    excludes padding from every statistic.
    """
    if logits.ndim != 3 or input_ids.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("Expected logits [batch,time,vocab] and token/mask matrices")
    if logits.shape[:2] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Logit, token, and attention-mask shapes must align")
    batch, time, vocab = logits.shape
    if time < 2 or vocab_chunk_size < 1:
        raise ValueError("At least two tokens and a positive vocabulary chunk are required")
    if len(utf8_byte_counts) != batch or len(was_truncated) != batch:
        raise ValueError("Per-row byte/truncation metadata must match batch size")

    # Keep the logits in their original low precision; only [B,T] reductions
    # and one vocabulary slice at a time are promoted to float32.
    scores = logits[:, :-1, :]
    targets = input_ids[:, 1:].to(device=scores.device, dtype=torch.long)
    valid = attention_mask[:, 1:].to(device=scores.device, dtype=torch.bool)
    if (valid.sum(1) == 0).any():
        raise ValueError("Every sequence needs at least one scored target token")
    target_scores = scores.gather(-1, targets.unsqueeze(-1)).squeeze(-1).float()
    log_z = torch.logsumexp(scores.float(), dim=-1)
    nll = log_z - target_scores
    max_score = torch.full_like(log_z, -torch.inf)
    expected_score = torch.zeros_like(log_z)
    observed_rank = torch.ones_like(log_z)
    for start in range(0, vocab, vocab_chunk_size):
        stop = min(vocab, start + vocab_chunk_size)
        chunk = scores[..., start:stop].float()
        max_score = torch.maximum(max_score, chunk.max(dim=-1).values)
        probability = torch.exp(chunk - log_z.unsqueeze(-1))
        expected_score += (probability * chunk).sum(dim=-1)
        observed_rank += (chunk > target_scores.unsqueeze(-1)).sum(dim=-1)
        del chunk, probability
    entropy = (log_z - expected_score).clamp_min(0.0)
    top1_probability = torch.exp(max_score - log_z)

    rows = []
    quantile_levels = torch.tensor(
        [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
        dtype=torch.float32,
        device=scores.device,
    )
    for row in range(batch):
        mask = valid[row]
        row_nll = nll[row, mask]
        row_entropy = entropy[row, mask]
        row_rank = observed_rank[row, mask]
        row_top1 = top1_probability[row, mask]
        count = row_nll.numel()
        quarter = max(1, (count + 3) // 4)
        nll_quantiles = torch.quantile(row_nll, quantile_levels)
        entropy_quantiles = torch.quantile(
            row_entropy,
            torch.tensor([0.10, 0.50, 0.90], device=scores.device),
        )
        high_entropy_mask = row_entropy >= torch.quantile(row_entropy, 0.75)
        low_entropy_mask = row_entropy <= torch.quantile(row_entropy, 0.25)
        rank_log = row_rank.log()
        byte_count = max(1, int(utf8_byte_counts[row]))
        values = [
            row_nll.mean(),
            row_nll.std(unbiased=False),
            row_nll.min(),
            row_nll.max(),
            *nll_quantiles.unbind(),
            row_nll[:quarter].mean(),
            row_nll[-quarter:].mean(),
            row_nll.sum() / byte_count,
            row_entropy.mean(),
            row_entropy.std(unbiased=False),
            *entropy_quantiles.unbind(),
            row_nll[high_entropy_mask].mean(),
            row_nll[low_entropy_mask].mean(),
            rank_log.mean(),
            torch.quantile(rank_log, torch.tensor(0.50, device=scores.device)),
            row_top1.mean(),
            (row_rank <= 1).float().mean(),
            (row_rank <= 5).float().mean(),
            (row_rank <= 10).float().mean(),
            (row_rank <= 100).float().mean(),
            torch.tensor(float(count), device=scores.device),
            torch.tensor(float(byte_count), device=scores.device),
            torch.tensor(float(bool(was_truncated[row])), device=scores.device),
        ]
        rows.append(torch.stack(values))
    return torch.stack(rows)


def validate_feature_schema(
    names: Sequence[str], width: int, expected: Sequence[str] = LIKELIHOOD_FEATURE_NAMES
) -> None:
    """Reject likelihood caches whose names or width drift from the protocol."""
    if tuple(names) != tuple(expected) or width != len(expected):
        raise ValueError("Likelihood feature order or width differs from V12 schema")
