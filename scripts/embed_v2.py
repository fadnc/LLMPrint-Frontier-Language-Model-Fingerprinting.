"""Cache frozen LUSR vectors for official passages only."""

from pathlib import Path

import numpy as np

from llmprint.data.official import read_passages
from llmprint.features.lusr import encode

if __name__ == "__main__":
    frame = read_passages(Path("data/raw/train.csv"), training=True)
    root = Path("artifacts/v2/embeddings")
    np.savez_compressed(
        root / "official_lusr.npz",
        ids=frame.id.to_numpy(dtype=str),
        vectors=encode(frame.text.tolist(), root / "lusr"),
    )
