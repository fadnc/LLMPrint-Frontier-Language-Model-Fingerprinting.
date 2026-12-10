"""Offline, row-independent V4 inference for a qualified B/LUAR/Claude blend."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.inference.smoke import aligned_probabilities


def encode_luar(texts: list[str], checkpoint: Path, profile) -> np.ndarray:
    """Apply the LUAR episode-length-one backbone, pooling and projection."""
    import json

    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    with profile.stage("luar_load") as info:
        config = json.loads((checkpoint / "config.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        backbone = AutoModel.from_config(
            AutoConfig.for_model(**config["backbone_config"])
        )
        saved = load_file(str(checkpoint / "model.safetensors"))
        projection = torch.nn.Linear(
            backbone.config.hidden_size, config["embedding_size"]
        )
        backbone.load_state_dict(
            {
                k.removeprefix("transformer."): v
                for k, v in saved.items()
                if k.startswith("transformer.")
            }
        )
        projection.load_state_dict(
            {
                k.removeprefix("linear."): v
                for k, v in saved.items()
                if k.startswith("linear.")
            }
        )
        del saved
        projection = projection.eval().to(device=device, dtype=dtype)
        backbone = backbone.eval().to(device=device, dtype=dtype)
        info["device"] = device
    blocks = []
    with profile.stage("luar_encode"), torch.inference_mode():
        for index in range(0, len(texts), 8):
            encoded = tokenizer(
                texts[index : index + 8],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            hidden = backbone(**encoded).last_hidden_state
            mask = encoded.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            blocks.append(projection(pooled).float().cpu().numpy())
    return np.vstack(blocks)


def predict(deploy, texts, checkpoint, head, specialist, settings, profile):
    """Use the pinned B path and two independent additive predictors."""
    base = deploy.combine(deploy.components(texts, profile), texts, "B", profile)
    deploy.encoder = None
    import gc

    gc.collect()
    embedding = encode_luar(texts, checkpoint, profile)
    with threadpool_limits(limits=deploy.threads), profile.stage("v4_blend"):
        add = aligned_probabilities(head, embedding)
        weight = settings["luar_weight"]
        p = np.exp(
            (1 - weight) * np.log(np.clip(base, 1e-12, 1))
            + weight * np.log(np.clip(add, 1e-12, 1))
        )
        p /= p.sum(1, keepdims=True)
        classes = settings["claude_classes"]
        indices = [MODEL_LABELS.index(c) for c in classes]
        aligned = [list(specialist.classes_).index(c) for c in classes]
        conditional = np.asarray(specialist.predict_proba(texts))[:, aligned]
        q = base.copy()
        current = base[:, indices]
        mix = settings["claude_mix"]
        q[:, indices] = (1 - mix) * current + mix * conditional * current.sum(
            1, keepdims=True
        )
        result = (p + q) / 2
        if not np.isfinite(result).all() or not np.allclose(result.sum(1), 1):
            raise ValueError("Invalid V4 probability matrix")
    return result
