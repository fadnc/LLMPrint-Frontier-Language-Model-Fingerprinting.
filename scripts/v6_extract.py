"""Cache pooled LUSR block activations in one offline forward pass."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModel, AutoTokenizer
from v5_baseline import digest, verify_release
from v31a_claude_specialist import SETTINGS, select_pool

from llmprint.training.v2 import load_data

CACHE = Path("artifacts/v6/embeddings")
REPORT = Path("reports/v6/training")


def run():
    cfg = yaml.safe_load(Path("configs/v6/layers.yaml").read_text())
    verify_release()
    canonical = Path("data/external/v6/canonical")
    manifest = json.loads(Path("reports/v6/data/corpus_summary.json").read_text())
    for name, entry in manifest["corpora"].items():
        if digest(canonical / name) != entry["sha256"]:
            raise ValueError(f"Audited corpus changed: {name}")
    external = pd.read_parquet(canonical / "publisher_attested.parquet")
    official, _ = load_data()
    old = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"),
        json.loads(SETTINGS.read_text()),
    )
    sets = {
        "official": (official.id, official.text),
        "external": (external.record_id, external.text),
        "v5source": (old.id, old.text),
    }
    checkpoint = Path("artifacts/v2_2/neural_release/lusr")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.set_num_threads(2)
    model = (
        AutoModel.from_pretrained(checkpoint, local_files_only=True)
        .to(device=device, dtype=dtype)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    results = []
    for name, (identifiers, texts) in sets.items():
        fingerprint = digest_text(identifiers, texts)
        marker = CACHE / f"{name}.json"
        if marker.exists():
            record = json.loads(marker.read_text())
            if (
                record["fingerprint"] == fingerprint
                and record["config"] == cfg
                and record["precision"] == str(dtype)
            ):
                results.append(record)
                continue
        start = perf_counter()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        shape = (model.config.num_hidden_layers, len(texts), model.config.hidden_size)
        arrays = {
            mode: np.lib.format.open_memmap(
                CACHE / f"{name}_{mode}.npy", mode="w+", dtype=np.float16, shape=shape
            )
            for mode in ("mean", "cls")
        }
        with torch.inference_mode():
            for offset in range(0, len(texts), cfg["batch_size"]):
                end = min(offset + cfg["batch_size"], len(texts))
                batch = tokenizer(
                    texts.iloc[offset:end].tolist(),
                    padding=True,
                    truncation=True,
                    max_length=cfg["max_tokens"],
                    return_tensors="pt",
                ).to(device)
                states = model(**batch, output_hidden_states=True).hidden_states[1:]
                mask = batch.attention_mask.unsqueeze(-1)
                for layer, state in enumerate(states):
                    mean = (state.float() * mask).sum(1) / mask.sum(1)
                    arrays["mean"][layer, offset:end] = mean.cpu().numpy()
                    arrays["cls"][layer, offset:end] = state[:, 0].float().cpu().numpy()
                if offset % 3200 == 0:
                    print(name, offset, "/", len(texts), flush=True)
        for array in arrays.values():
            array.flush()
        record = {
            "dataset": name,
            "rows": len(texts),
            "layers": shape[0],
            "width": shape[2],
            "seconds": perf_counter() - start,
            "device": device,
            "precision": str(dtype),
            "peak_vram": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            "bytes": sum(
                (CACHE / f"{name}_{mode}.npy").stat().st_size for mode in arrays
            ),
            "fingerprint": fingerprint,
            "config": cfg,
        }
        marker.write_text(json.dumps(record, indent=2))
        results.append(record)
        print(record, flush=True)
    pd.DataFrame(results).drop(columns=["config"]).to_csv(
        REPORT / "runtime_benchmarks.csv", index=False
    )


def digest_text(identifiers, texts):
    import hashlib

    index = hashlib.sha256()
    for row, text in zip(identifiers, texts, strict=True):
        index.update(str(row).encode())
        index.update(b"\0")
        index.update(hashlib.sha256(text.encode()).digest())
    return index.hexdigest()


if __name__ == "__main__":
    run()
