"""Measure batched inference with legitimate official passages."""

import hashlib
import json
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from llmprint.data.official import read_passages
from llmprint.inference.smoke import Predictor


def memory() -> int | None:
    """Read the current process's peak resident memory where supported."""
    if os.name == "nt":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak",
                    "current",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                )
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle),
            ctypes.byref(counters),
            counters.size,
        ):
            return counters.peak
        return None
    import resource

    result = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result if platform.system() == "Darwin" else result * 1024


def main() -> None:
    """Record artifact integrity, package compatibility, and 4,000-row inference."""
    path = Path("artifacts/checkpoints/smoke_final.joblib")
    data = read_passages(Path("data/raw/train.csv"), training=True)
    texts = [data.text.iat[i % len(data)] for i in range(4000)]
    start = perf_counter()
    predictor = Predictor(path)
    load_seconds = perf_counter() - start
    start = perf_counter()
    predictions = predictor.predict_batch(texts)
    elapsed = perf_counter() - start
    if len(predictions) != len(texts):
        raise RuntimeError("Incomplete inference benchmark")
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cores": os.cpu_count(),
        "disk_free_bytes": shutil.disk_usage(".").free,
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "pyarrow",
                "joblib",
            )
        },
        "inference_rows": len(texts),
        "batch_size": 128,
        "inference_seconds": elapsed,
        "model_load_seconds": load_seconds,
        "process_peak_rss_bytes": memory(),
        "artifact_bytes": path.stat().st_size,
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    Path("reports/smoke_resource_usage.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
