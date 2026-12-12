"""Inventory supplied Kaggle notebooks without executing any notebook code."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

NOTEBOOKS = [
    "ntl-0730-queue-ramp.ipynb",
    "0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb",
    "ntl-fork-amanatar-0731.ipynb",
    "0-734-glm-ramp-class-tagged-gpt-sibling-lm.ipynb",
    "name-that-llm-reference-lm-redivide.ipynb",
    "ntl-0731-tiebreak.ipynb",
    "name-that-llm-glm-review-and-sibling-odds.ipynb",
    "ntl-the-line-up-who-is-mistaken-for-whom.ipynb",
]

MAGIC = re.compile(r"^%%writefile\s+(.+?)\s*$", re.IGNORECASE)
SECURITY_MARKERS = re.compile(
    r"(?:pip\s+install|curl\s|wget\s|requests\.(?:get|post)|urlopen|"
    r"trust_remote_code\s*=\s*True|torch\.load|pickle\.load|joblib\.load|"
    r"subprocess\.|os\.system|triton|FAST_COMMIT|kaggle/input)",
    re.IGNORECASE,
)


def sha256_bytes(value: bytes) -> str:
    """Hash bytes using SHA-256."""
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    """Hash UTF-8 text using SHA-256."""
    return sha256_bytes(value.encode("utf-8"))


def cell_source(cell: dict[str, Any]) -> str:
    """Return notebook cell source as text."""
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def safe_notebook_dir(filename: str) -> str:
    """Create a stable filesystem-safe notebook directory name."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem).strip("_")


def output_inventory(cell: dict[str, Any]) -> list[dict[str, Any]]:
    """Record output metadata and text hashes without decoding binary payloads."""
    summaries = []
    for output_index, output in enumerate(cell.get("outputs", [])):
        data = output.get("data", {})
        text_parts = []
        for mime, value in data.items():
            if mime.startswith("text/") or mime == "application/json":
                text = "".join(value) if isinstance(value, list) else str(value)
                text_parts.append(text)
        joined = "\n".join(text_parts)
        summaries.append(
            {
                "index": output_index,
                "output_type": output.get("output_type", "unknown"),
                "mime_types": sorted(data),
                "text_chars": len(joined),
                "text_sha256": sha256_text(joined) if joined else "",
                "has_binary_or_image": any(
                    mime.startswith("image/")
                    or mime in {"application/octet-stream", "application/zip"}
                    for mime in data
                ),
                "ename": output.get("ename", ""),
                "evalue": str(output.get("evalue", ""))[:300],
            }
        )
    return summaries


def inspect() -> dict[str, Any]:
    """Extract writefile sources and write a complete cell inventory."""
    repo = Path.cwd()
    source_root = repo / "public notebook"
    output_root = repo / "references" / "v8_2_public_notebooks"
    extracted_root = output_root / "extracted"
    output_root.mkdir(parents=True, exist_ok=True)
    extracted_root.mkdir(parents=True, exist_ok=True)

    inventory_rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"notebooks": []}
    transcript: list[str] = [
        "# Supplied notebook text inventory",
        "",
        "All eight original notebooks were parsed as JSON. No notebook code or output payload was executed or deserialized.",
    ]
    module_rows: list[dict[str, Any]] = []

    for filename in NOTEBOOKS:
        path = source_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required supplied notebook not found: {path}")
        raw = path.read_bytes()
        notebook = json.loads(raw.decode("utf-8"))
        notebook_dir = safe_notebook_dir(filename)
        module_dir = extracted_root / notebook_dir
        module_dir.mkdir(parents=True, exist_ok=True)
        cells = notebook.get("cells", [])
        notebook_record: dict[str, Any] = {
            "filename": filename,
            "sha256": sha256_bytes(raw),
            "size_bytes": len(raw),
            "cell_count": len(cells),
            "metadata_keys": sorted(notebook.get("metadata", {})),
            "extracted_modules": [],
            "output_summary": [],
        }
        transcript.extend(["", f"## {filename}", "", f"Notebook SHA-256: `{notebook_record['sha256']}`", ""])

        for cell_index, cell in enumerate(cells):
            source = cell_source(cell)
            cell_type = cell.get("cell_type", "unknown")
            outputs = output_inventory(cell)
            marker_hits = sorted(set(SECURITY_MARKERS.findall(source)))
            first_line = next((line.strip() for line in source.splitlines() if line.strip()), "")
            inventory_rows.append(
                {
                    "notebook": filename,
                    "cell_index": cell_index,
                    "cell_type": cell_type,
                    "execution_count": cell.get("execution_count", ""),
                    "source_chars": len(source),
                    "source_lines": len(source.splitlines()),
                    "source_sha256": sha256_text(source),
                    "first_nonempty_line": first_line[:240],
                    "security_markers": ";".join(marker_hits),
                    "output_count": len(outputs),
                    "output_metadata": json.dumps(outputs, ensure_ascii=False),
                }
            )
            notebook_record["output_summary"].extend(
                {"cell_index": cell_index, **item} for item in outputs
            )

            if cell_type == "markdown":
                transcript.extend([f"### Markdown cell {cell_index}", "", source, ""])

            if cell_type == "code":
                match = MAGIC.match(source.splitlines()[0]) if source.splitlines() else None
                if match:
                    raw_target = match.group(1).strip().strip("'\"")
                    target_name = Path(raw_target).name
                    if not target_name or target_name in {".", ".."}:
                        raise ValueError(f"Unsafe/empty %%writefile target at {filename}:{cell_index}")
                    body = "\n".join(source.splitlines()[1:])
                    target = module_dir / target_name
                    target.write_text(body.rstrip() + "\n", encoding="utf-8")
                    digest = sha256_text(body.rstrip() + "\n")
                    module = {
                        "notebook": filename,
                        "cell_index": cell_index,
                        "original_target": match.group(1).strip(),
                        "extracted_path": str(target.relative_to(repo)).replace("\\", "/"),
                        "sha256": digest,
                        "bytes": target.stat().st_size,
                        "markers": marker_hits,
                    }
                    module_rows.append(module)
                    notebook_record["extracted_modules"].append(module)

        manifest["notebooks"].append(notebook_record)

    inv_path = output_root / "cell_inventory.csv"
    with inv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory_rows[0]))
        writer.writeheader()
        writer.writerows(inventory_rows)

    modules_path = output_root / "module_inventory.csv"
    with modules_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(module_rows[0]))
        writer.writeheader()
        writer.writerows(module_rows)

    (output_root / "markdown_transcript.md").write_text("\n".join(transcript), encoding="utf-8")
    (output_root / "notebook_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "notebooks": len(manifest["notebooks"]),
        "cells": len(inventory_rows),
        "extracted_modules": len(module_rows),
        "output": str(output_root),
    }


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
