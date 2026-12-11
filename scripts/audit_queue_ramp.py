"""Forensic inventory and safe source extraction for the supplied Kaggle notebook."""

import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import nbformat

BOOK = Path("ntl-0730-queue-ramp.ipynb")
OUT = Path("references/ntl_queue_ramp")
REPORT = Path("reports/v6/reproduction")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    raw = BOOK.read_bytes()
    nb = nbformat.reads(raw.decode("utf-8"), as_version=4)
    if len(nb.cells) != 64:
        raise ValueError(f"Expected supplied 64-cell notebook, got {len(nb.cells)}")
    (OUT / "original" / "ntl-0730-queue-ramp.ipynb").write_bytes(raw)
    rows = []
    modules = []
    urls = set()
    refs = set()
    installs = []
    dynamic = []
    hardpaths = []
    for i, cell in enumerate(nb.cells):
        s = cell.source
        kind = cell.cell_type
        role = "documentation" if kind == "markdown" else "code"
        if kind == "code":
            if "%%writefile" in s:
                role = "module implementation"
                match = re.search(r"^%%writefile\s+(\S+)", s, re.MULTILINE)
                if not match:
                    raise ValueError(f"No writefile path at cell {i}")
                name = Path(match.group(1)).name
                if name in {"", ".."} or "/" in name or "\\" in name:
                    raise ValueError(f"Unsafe module name {name}")
                body = s[match.end() :].lstrip("\r\n")
                if name.endswith(".py"):
                    ast.parse(body)
                (OUT / "extracted" / name).write_text(body, encoding="utf-8")
                modules.append(
                    {
                        "cell": i,
                        "original_path": match.group(1),
                        "file": name,
                        "sha256": sha(body.encode()),
                    }
                )
            elif i in {7, 8, 9, 10, 11}:
                role = "environment and artifact validation"
            elif i == 32:
                role = "reader execution and ensemble inference"
            elif i == 33:
                role = "GLM likelihood subprocess and final submission"
            elif i == 36:
                role = "decision refinement and submission writing"
            elif i in {37, 38, 39}:
                role = "preview, mask test and submission validation"
            elif i >= 45:
                role = "offline research visualization"
        rows.append(
            {
                "cell": i,
                "type": kind,
                "role": role,
                "chars": len(s),
                "outputs": len(cell.get("outputs", [])),
                "first_line": s.splitlines()[0][:180] if s.splitlines() else "",
            }
        )
        refs.update(
            re.findall(
                r"https?://(?:www\.)?kaggle\.com/(?:datasets|code)/([\w.-]+/[\w.-]+)", s
            )
        )
        for marker in ("dataset_sources", "kernel_sources", "model_sources"):
            start = s.find(marker)
            if start >= 0 and i == 8:
                refs.update(
                    re.findall(
                        r"['\"]([\w.-]+/[\w.-]+)['\"]",
                        s[start : s.find("PB115_FILES", start)],
                    )
                )
        urls.update(re.findall(r"https?://[^\s)\]>]+", s))
        installs += [
            f"cell {i}: {x[:200]}"
            for x in re.findall(
                r"(?im)^.*(?:pip install|subprocess\.run|Popen\(|subprocess\.call|tarfile\.|pickle\.load|joblib\.load).*$ ",
                s,
            )
        ]
        dynamic += [
            f"cell {i}: {x[:240]}"
            for x in re.findall(
                r".{0,100}(?:glob\.glob|rglob\(|Path\.glob|recursive=True).{0,160}", s
            )
        ]
        hardpaths += [
            f"cell {i}: {x}"
            for x in sorted(set(re.findall(r"/(?:kaggle|tmp)/[^\s\'\"]+", s)))
        ]
    for name in ["cell_inventory.csv"]:
        with (REPORT / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    with (REPORT / "extracted_modules.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=["cell", "original_path", "file", "sha256"])
        w.writeheader()
        w.writerows(modules)
    (OUT / "manifests" / "notebook_sha256.txt").write_text(
        sha(raw) + "  ntl-0730-queue-ramp.ipynb\n"
    )
    (OUT / "manifests" / "notebook_references.json").write_text(
        json.dumps(
            {
                "notebook_sha256": sha(raw),
                "cells": len(nb.cells),
                "modules": modules,
                "references": sorted(refs),
                "urls": sorted(urls),
                "dynamic_discovery": dynamic,
                "hardcoded_paths": hardpaths,
                "installation_and_execution": installs,
            },
            indent=2,
        )
    )
    print(
        "sha256",
        sha(raw),
        "cells",
        len(rows),
        "modules",
        len(modules),
        "refs",
        len(refs),
        "urls",
        len(urls),
    )


if __name__ == "__main__":
    main()
