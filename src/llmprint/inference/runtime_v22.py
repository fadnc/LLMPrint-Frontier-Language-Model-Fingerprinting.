"""Timing and process telemetry for V2.2 prediction."""

import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time

import psutil


class Profile:
    """Emit a flushed record for each completed or failed stage."""

    def __init__(self, output: Path | None = None, **context):
        self.output = output
        self.context = context
        self.process = psutil.Process()
        self.torch = None
        self.cuda = False

    @contextmanager
    def stage(self, stage, **detail):
        wall, cpu = perf_counter(), process_time()
        rss_before = self.process.memory_info().rss
        status = "ok"
        print(f"START {stage}", flush=True)
        try:
            yield detail
        except BaseException:
            status = "failed"
            raise
        finally:
            memory = self.process.memory_info()
            peak = getattr(memory, "peak_wset", None)
            if peak is None and os.name == "posix":
                import resource

                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                if os.uname().sysname != "Darwin":
                    peak *= 1024
            cuda = self.torch.cuda if self.cuda else None
            row = {
                **self.context,
                "stage": stage,
                "status": status,
                "wall_seconds": perf_counter() - wall,
                "cpu_seconds": process_time() - cpu,
                "rss_before": rss_before,
                "rss_bytes": memory.rss,
                "peak_rss_bytes": peak,
                "threads": self.process.num_threads(),
                "gpu_allocated": cuda.memory_allocated() if cuda else None,
                "gpu_reserved": cuda.memory_reserved() if cuda else None,
                "gpu_peak_allocated": cuda.max_memory_allocated() if cuda else None,
                "gpu_peak_reserved": cuda.max_memory_reserved() if cuda else None,
                "detail": json.dumps(detail, sort_keys=True),
            }
            print(json.dumps(row), flush=True)
            if self.output:
                self.output.parent.mkdir(parents=True, exist_ok=True)
                with self.output.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, list(row))
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)


def matrix_info(matrix):
    """Record shape, type, and stored entries without densifying."""
    return {
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "nnz": int(matrix.nnz) if hasattr(matrix, "nnz") else None,
    }
