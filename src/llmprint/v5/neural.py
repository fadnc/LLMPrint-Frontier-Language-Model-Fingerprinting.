"""Offline selective adaptation and supervised heads for independent passages."""

import torch
from torch import nn
from transformers import AutoModel


class LowRankLinear(nn.Module):
    """Frozen affine transform with a zero-initialized trainable low-rank update."""

    def __init__(self, linear: nn.Linear, rank: int):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.up(self.down(x))


class AttributionModel(nn.Module):
    """Masked mean pooling and exact-model classification."""

    def __init__(self, checkpoint, labels: int, mode: str, rank: int, layers: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            add_pooling_layer=False,
        )
        self.encoder.requires_grad_(False)
        if mode == "lora":
            for layer in self.encoder.encoder.layer[-layers:]:
                attention = layer.attention.self
                for name in ("query", "value"):
                    setattr(
                        attention, name, LowRankLinear(getattr(attention, name), rank)
                    )
        if mode == "unfreeze":
            self.encoder.encoder.layer[-1].requires_grad_(True)
        self.head = nn.Sequential(
            nn.LayerNorm(self.encoder.config.hidden_size),
            nn.Dropout(0.1),
            nn.Linear(self.encoder.config.hidden_size, labels),
        )

    def embed(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.embed(inputs))
