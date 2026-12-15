"""Create a runtime-only V9-C rehearsal using official passage text."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kaggle/v9c/submission_v9c.ipynb"
OUT = ROOT / "kaggle/v12_v9_runtime"


def build(rows: int = 4000) -> None:
    notebook = nbformat.read(SOURCE, as_version=4)
    cell = notebook.cells[1]
    old = 'test = pd.read_csv(COMP_ROOT / "test.csv")\ntest["text"] = test["text"].fillna("").astype(str)'
    new = (
        'runtime_source = pd.read_csv(COMP_ROOT / "train.csv", usecols=["text"])\n'
        'runtime_source["text"] = runtime_source["text"].fillna("").astype(str)\n'
        f'BENCH_ROWS = {rows}\n'
        'runtime_texts = np.resize(runtime_source["text"].to_numpy(), BENCH_ROWS)\n'
        'test = pd.DataFrame({"id": [f"runtime-{i:06d}" for i in range(BENCH_ROWS)], "text": runtime_texts})\n'
        'print("RUNTIME_ONLY_DIAGNOSTIC: no accuracy computed; inputs sampled cyclically from official train text", flush=True)'
    )
    if old not in cell.source:
        raise RuntimeError("V9-C input-loading block no longer matches the audited source")
    cell.source = cell.source.replace(old, new)
    cell.source = cell.source.replace(
        "import torch\n",
        "import torch\nimport psutil\n",
        1,
    ).replace(
        "assert torch.cuda.is_available(), 'GPU required for Qwen3 reader inference.'",
        "assert torch.cuda.is_available(), 'GPU required for Qwen3 reader inference.'",
        1,
    )
    final_cell = notebook.cells[14]
    final_cell.source = final_cell.source.replace(
        "elapsed=time.time()-T0\n",
        "elapsed=time.time()-T0\n"
        "gpu_memory=[]\n"
        "for i in range(torch.cuda.device_count()):\n"
        " try: gpu_memory.append({'device':i,'peak_allocated_bytes':int(torch.cuda.max_memory_allocated(i)),'peak_reserved_bytes':int(torch.cuda.max_memory_reserved(i))})\n"
        " except RuntimeError as exc: gpu_memory.append({'device':i,'measurement_error':str(exc)})\n"
        "process_rss_bytes=int(psutil.Process().memory_info().rss)\n",
        1,
    ).replace(
        "'elapsed_seconds':elapsed,'output_schema':check.columns.tolist()",
        "'elapsed_seconds':elapsed,'gpu_peak_memory':gpu_memory,'process_rss_bytes':process_rss_bytes,'output_schema':check.columns.tolist()",
        1,
    )
    notebook.nbformat_minor = 5
    notebook.cells.append(
        nbformat.v4.new_markdown_cell(
            "Runtime-only rehearsal of the pinned V9-C inference recipe. It uses 4,000 "
            "runtime IDs and official passage text solely to measure throughput. No labels "
            "or accuracy metrics are computed. This notebook is not a competition submission."
        )
    )
    nbformat.validate(notebook, version=4, version_minor=5)
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, OUT / "v9c_runtime_only.ipynb")
    metadata = {
        "id": "fad1928/llmprint-v12-v9c-runtime-only",
        "title": "LLMPrint V12 V9C Runtime Only",
        "code_file": "v9c_runtime_only.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [
            "nishantdahal/ntl-two-stage-lora",
            "nuridudak/ntl-two-stage-encoders",
            "josephadamski91/ntl-atlas-qwen3-8b-v1",
        ],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": [
            "qwen-lm/qwen-3/Transformers/14b-base/1",
            "qwen-lm/qwen-3/Transformers/8b-base/1",
        ],
    }
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    build()
