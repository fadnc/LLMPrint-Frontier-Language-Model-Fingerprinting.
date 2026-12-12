"""Build the offline Kaggle notebook for the pinned ATLAS diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle" / "v9_atlas_diagnostic"
ATLAS_SOURCE = ROOT / "src" / "llmprint" / "v9" / "atlas.py"


def _cell(source: str, *, index: int, kind: str = "code") -> dict[str, object]:
    cell: dict[str, object] = {
        "cell_type": kind,
        "id": f"v9-atlas-{index}",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build() -> None:
    """Write a private, genuine-inference Kaggle diagnostic and metadata."""
    atlas_source = ATLAS_SOURCE.read_text(encoding="utf-8")
    ensemble_import = "from llmprint.v9.ensemble import validate_probabilities\n"
    inline_validation = '''\ndef validate_probabilities(probabilities, *, rows=None, classes=None, atol=1e-5):
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or (rows is not None and matrix.shape[0] != rows):
        raise ValueError("Probability matrix shape mismatch")
    if classes is not None and matrix.shape[1] != classes:
        raise ValueError("Probability class count mismatch")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Probabilities must be finite and nonnegative")
    sums = matrix.sum(axis=1)
    if (sums <= 0).any() or not np.allclose(sums, 1.0, atol=atol, rtol=0):
        raise ValueError("Probability rows must sum to one")
    return matrix / sums[:, None]
'''
    if ensemble_import not in atlas_source:
        raise ValueError("AtlasReader module changed; update notebook embedding explicitly")
    embedded_source = atlas_source.replace(ensemble_import, inline_validation, 1)
    markdown = """# LLMPrint V9 ATLAS genuine-inference diagnostic

This private, internet-disabled notebook runs Joseph Adamski's published NTL ATLAS Qwen3-8B adapter. Attribution: [artifact page](https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1), [ATLAS paper](https://arxiv.org/abs/2610.19583). The adapter is CC BY-SA 4.0; bundled code is Apache-2.0; Qwen3-8B-Base is Apache-2.0. The adapter was trained on all 2,699 official rows, so this notebook reports runtime and actual passage inference only, never an official-train validation score.

The run uses actual test passages and the pinned offline Qwen base plus adapter. No placeholder or preview branch exists. The first version is deliberately the three visible passages; scaling follows only after its measured throughput and memory are reviewed.
"""
    bootstrap = r'''import gc, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
import transformers

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

ATLAS_ROOT_CANDIDATES = [
    Path("/kaggle/input/ntl-atlas-qwen3-8b-v1/atlas_adapter/atlas_adapter"),
    Path("/kaggle/input/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1/atlas_adapter/atlas_adapter"),
]
ATLAS_ROOT_MATCHES = [p for p in ATLAS_ROOT_CANDIDATES if (p / "adapters.safetensors").is_file()]
assert len(ATLAS_ROOT_MATCHES) == 1, (
    f"Expected exactly one ATLAS mount from {ATLAS_ROOT_CANDIDATES}; "
    f"top-level inputs={sorted(p.name for p in Path('/kaggle/input').iterdir())}"
)
ATLAS_ROOT = ATLAS_ROOT_MATCHES[0]
BASE_ROOT = Path("/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1")
COMP_ROOT = Path("/kaggle/input/competitions/name-that-llm")
LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]
assert torch.cuda.is_available(), "ATLAS requires Kaggle GPU"
assert (ATLAS_ROOT / "adapters.safetensors").is_file(), f"Missing adapter under {ATLAS_ROOT}"
assert (BASE_ROOT / "config.json").is_file(), f"Missing pinned Qwen base under {BASE_ROOT}"
test = pd.read_csv(COMP_ROOT / "test.csv")
official_train_sha256 = hashlib.sha256((COMP_ROOT / "train.csv").read_bytes()).hexdigest()
assert official_train_sha256 == "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
assert {"id", "text"}.issubset(test.columns)
assert test["id"].notna().all() and test["id"].is_unique
print("RELEASE", "v9-atlas-diagnostic-r1", flush=True)
print("PYTHON", platform.python_version(), "TORCH", torch.__version__,
      "TRANSFORMERS", transformers.__version__, flush=True)
print("GPU", json.dumps({"count": torch.cuda.device_count(),
      "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
      "memory_bytes": [torch.cuda.get_device_properties(i).total_memory
                       for i in range(torch.cuda.device_count())]}, sort_keys=True), flush=True)
print("INPUT_ROWS", len(test), "VISIBLE_DIAGNOSTIC_ROWS", min(3, len(test)), flush=True)
print("OFFICIAL_TRAIN_SHA256", official_train_sha256, flush=True)
'''
    write_reader = "%%writefile /kaggle/working/v9_atlas_reader.py\n" + embedded_source
    run = r'''import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import psutil

spec = importlib.util.spec_from_file_location(
    "v9_atlas_reader", "/kaggle/working/v9_atlas_reader.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

reader = module.AtlasReader(
    package_root=ATLAS_ROOT,
    base_model_root=BASE_ROOT,
    expected_labels=LABELS,
    batch_size=1,
)
load_started = time.perf_counter()
reader.load()
load_seconds = time.perf_counter() - load_started
texts = test["text"].fillna("").astype(str).tolist()[:3]
predict_started = time.perf_counter()
probabilities = reader.predict_proba(texts)
predict_seconds = time.perf_counter() - predict_started
assert probabilities.shape == (len(texts), 18)
assert np.isfinite(probabilities).all()
assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
rss_gb = psutil.Process().memory_info().rss / 1024**3
vram = [{"allocated_gb": torch.cuda.memory_allocated(i)/1024**3,
         "reserved_gb": torch.cuda.memory_reserved(i)/1024**3,
         "peak_allocated_gb": torch.cuda.max_memory_allocated(i)/1024**3,
         "peak_reserved_gb": torch.cuda.max_memory_reserved(i)/1024**3}
        for i in range(torch.cuda.device_count())]
result = {
    "release": "v9-atlas-diagnostic-r1",
    "artifact": "josephadamski91/ntl-atlas-qwen3-8b-v1",
    "base": "qwen-lm/qwen-3/Transformers/8b-base/1",
    "base_revision": reader.expected_base_revision,
    "official_train_sha256": official_train_sha256,
    "input_rows": len(test),
    "scored_rows": len(texts),
    "class_order": LABELS,
    "class_probabilities_shape": list(probabilities.shape),
    "load_seconds": load_seconds,
    "predict_seconds": predict_seconds,
    "process_rss_gb": rss_gb,
    "gpu": vram,
    "internet_disabled": True,
    "validation_accuracy_reported": False,
}
Path("/kaggle/working/atlas_diagnostic.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
np.savez_compressed(
    "/kaggle/working/atlas_visible_probabilities.npz",
    ids=test["id"].astype(str).tolist()[:len(texts)],
    labels=np.asarray(LABELS),
    probabilities=probabilities,
)
print("ATLAS_DIAGNOSTIC", json.dumps(result, sort_keys=True), flush=True)
reader.unload()
del reader, probabilities
gc.collect()
torch.cuda.empty_cache()
print("ATLAS_UNLOAD_COMPLETE", flush=True)
'''
    notebook = {
        "cells": [
            _cell(markdown, index=0, kind="markdown"),
            _cell(bootstrap, index=1),
            _cell(write_reader, index=2),
            _cell(run, index=3),
        ],
        "metadata": {
            "kaggle": {"accelerator": "NvidiaTeslaT4", "dataSources": [
                {"sourceType": "competition", "competitionId": 1,
                 "sourceId": "name-that-llm"},
                {"sourceType": "datasetVersion", "sourceId": 12657014},
                {"sourceType": "modelInstanceVersion", "sourceId": 363140},
            ]},
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostic_v9_atlas.ipynb").write_text(
        json.dumps(notebook, indent=1), encoding="utf-8"
    )
    metadata = {
        "id": "fad1928/llmprint-v9-atlas-genuine-inference-diagnostic",
        "title": "LLMPrint V9 Atlas Genuine Inference Diagnostic",
        "code_file": "diagnostic_v9_atlas.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["josephadamski91/ntl-atlas-qwen3-8b-v1"],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"],
    }
    (OUT / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
