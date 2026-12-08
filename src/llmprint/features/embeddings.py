"""Frozen local MiniLM embeddings with in-process reuse across grouped folds."""

import os
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_CACHE: dict[str, np.ndarray] = {}


def snapshot_path() -> Path:
    """Return the pinned, already-present checkpoint or a packaged copy."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    cached = hub / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / REVISION
    snapshot = Path(os.environ.get("LLMPRINT_MINILM_DIR", cached))
    if not (snapshot / "model.safetensors").is_file():
        raise FileNotFoundError(f"Offline MiniLM revision {REVISION} is unavailable")
    return snapshot


@lru_cache(maxsize=1)
def encoder():
    """Load frozen MiniLM from local weights."""
    import torch
    from sentence_transformers import SentenceTransformer

    snapshot = snapshot_path()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(str(snapshot), device=device)
    print(
        f"Using {MODEL_ID}@{REVISION} on {device} with sentence-transformers "
        f"{version('sentence-transformers')}",
        flush=True,
    )
    return model


def frozen_embeddings(texts) -> np.ndarray:
    """Encode each distinct passage independently, caching no fitted dataset transforms."""
    missing = list(dict.fromkeys(text for text in texts if text not in _CACHE))
    if missing:
        model = encoder()
        encoded = model.encode(
            missing,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        _CACHE.update(zip(missing, encoded))
    result = np.stack([_CACHE[text] for text in texts])
    if len(_CACHE) > 6000:
        _CACHE.clear()
    return result
