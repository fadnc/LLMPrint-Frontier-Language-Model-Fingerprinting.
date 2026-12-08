"""Report local package, hardware, and dataset file availability."""

import argparse
import ctypes
import os
import platform
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def available_ram() -> int | None:
    """Return available physical RAM in bytes where detectable."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", wintypes.DWORD),
                ("memory_load", wintypes.DWORD),
                ("total_phys", ctypes.c_ulonglong),
                ("available_phys", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_phys
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
    return None


def report_torch() -> None:
    """Report optional PyTorch and CUDA status."""
    try:
        import torch
    except (ImportError, OSError) as error:
        print(f"PyTorch unavailable ({error})")
        return
    print(f"PyTorch: {torch.__version__}")
    try:
        cuda_available = torch.cuda.is_available()
        print(f"CUDA available: {cuda_available}")
        if cuda_available:
            for device in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(device)
                free, total = torch.cuda.mem_get_info(device)
                print(f"GPU {device}: {name}, {free / GIB:.1f}/{total / GIB:.1f} GiB free")
    except (RuntimeError, OSError) as error:
        print(f"CUDA device details unavailable ({error})")


def main() -> None:
    """Print a diagnostic report without loading dataset contents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=os.getenv("LLMPRINT_DATA_DIR", "data/raw")
    )
    args = parser.parse_args()
    print(f"Python: {platform.python_version()}")
    print(f"OS: {platform.platform()}")
    ram = available_ram()
    print("Available RAM: unknown" if ram is None else f"Available RAM: {ram / GIB:.1f} GiB")

    with (ROOT / "pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    for name in dependencies:
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
        print(f"{name}: {installed}")
    report_torch()

    for directory, filenames in (
        (ROOT / args.data_dir, ("train.csv", "test.csv", "sample_submission.parquet")),
        (
            ROOT / "data/external/extras-anonymous",
            ("train.csv", "train_competition_format.csv"),
        ),
    ):
        for filename in filenames:
            path = directory / filename
            display = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            print(f"{display}: {'present' if path.is_file() else 'missing'}")


if __name__ == "__main__":
    main()
