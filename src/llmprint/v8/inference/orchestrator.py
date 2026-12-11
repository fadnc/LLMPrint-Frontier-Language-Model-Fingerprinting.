"""Run readers sequentially, validate outputs, and persist aligned matrices."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from llmprint.v8.ensemble import align_class_order, validate_probabilities
from llmprint.v8.readers.base import BaseReader


def _gpu_memory() -> list[dict[str, int]]:
    """Return CUDA allocated/reserved bytes when torch is available."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    return [
        {
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
        }
        for index in range(torch.cuda.device_count())
    ]


def release_resources() -> None:
    """Collect Python objects and clear CUDA allocator caches if available."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def run_reader(
    reader: BaseReader,
    texts: list[str],
    canonical_labels: tuple[str, ...],
    output_path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute one reader and atomically save row-aligned, class-aligned output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    peak_rss = int(process.memory_info().rss)
    probabilities: np.ndarray | None = None
    loaded = False
    try:
        reader.load()
        loaded = True
        raw = reader.predict_proba(texts)
        probabilities = align_class_order(
            raw, reader.metadata.class_order, canonical_labels
        )
        if probabilities.shape != (len(texts), len(canonical_labels)):
            raise ValueError("reader output shape does not match inputs and labels")
        validate_probabilities(probabilities)
        peak_rss = max(peak_rss, int(process.memory_info().rss))
    finally:
        if loaded:
            reader.unload()
        release_resources()

    if probabilities is None:
        raise RuntimeError("reader produced no probability output")
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            probabilities=probabilities.astype(np.float32),
            labels=np.asarray(canonical_labels, dtype=str),
            rows=np.arange(len(texts), dtype=np.int64),
        )
    temp_path.replace(output_path)
    measurements = {
        "reader": reader.metadata.identifier,
        "artifact_version": reader.metadata.artifact_version,
        "rows": len(texts),
        "wall_seconds": time.perf_counter() - started_wall,
        "cpu_seconds": time.process_time() - started_cpu,
        "rss_bytes_after_unload": int(process.memory_info().rss),
        "peak_rss_bytes_observed": peak_rss,
        "gpu_memory_after_unload": _gpu_memory(),
        "output_path": str(output_path),
        "class_order": list(canonical_labels),
    }
    return probabilities, measurements


def write_runtime_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write a JSON run manifest using an atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
