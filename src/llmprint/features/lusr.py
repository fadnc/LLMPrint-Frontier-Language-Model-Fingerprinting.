"""Frozen, local-only LUSR style embeddings."""

from pathlib import Path
from time import perf_counter

import numpy as np

REVISION = "ab7852825ad1be40112bbfdaf1f9e2315a1727b7"


def encode(texts: list[str], checkpoint: Path, batch_size: int = 12) -> np.ndarray:
    """Return attention-masked mean style vectors from the pinned local checkpoint."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModel.from_pretrained(checkpoint, local_files_only=True)
        .eval()
        .to(device=device, dtype=torch.float16 if cuda else torch.float32)
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[offset : offset + batch_size],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            vectors.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1)).cpu().numpy())
    result = np.concatenate(vectors)
    peak = torch.cuda.max_memory_allocated() if cuda else None
    print(
        f"LUSR {REVISION} | {device} | {len(texts)} rows | {perf_counter() - start:.2f}s | peak VRAM {peak}",
        flush=True,
    )
    return result
