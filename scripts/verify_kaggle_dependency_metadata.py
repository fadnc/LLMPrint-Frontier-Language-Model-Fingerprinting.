"""Refresh public Kaggle dataset availability, license declarations and sizes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

REGISTRY = Path("reports/v6/reproduction/dependency_registry.csv")
METADATA = Path("references/ntl_queue_ramp/metadata/dataset_dependencies")


def main() -> None:
    dependencies = pd.read_csv(REGISTRY)
    dataset_rows = dependencies.loc[dependencies.kind == "dataset"].copy()
    METADATA.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    outputs = []
    for row in dataset_rows.itertuples(index=False):
        ref = row.identifier
        owner, slug = ref.split("/", 1)
        destination = METADATA / f"{owner}__{slug}"
        try:
            api.dataset_metadata(ref, str(destination))
            metadata = json.loads(
                (destination / "dataset-metadata.json").read_text(encoding="utf-8")
            )
            info = metadata.get("info", {})
            listing = api.dataset_list_files(ref)
            files = [
                {"name": item.name, "bytes": item.total_bytes}
                for item in listing.dataset_files
            ]
            outputs.append(
                {
                    "kind": "dataset",
                    "identifier": ref,
                    "availability": "public metadata accessible",
                    "owner": info.get("ownerUser", owner),
                    "license": ";".join(
                        license_item.get("name", "unknown")
                        for license_item in info.get("licenses", [])
                    )
                    or "not declared",
                    "file_count": len(files),
                    "total_bytes": sum(item["bytes"] for item in files),
                    "metadata_path": destination.as_posix(),
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001 - record public endpoint failures
            outputs.append(
                {
                    "kind": "dataset",
                    "identifier": ref,
                    "availability": "unavailable or metadata request failed",
                    "owner": owner,
                    "license": "unverified",
                    "file_count": 0,
                    "total_bytes": 0,
                    "metadata_path": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    verified = pd.DataFrame(outputs)
    verified.to_csv("reports/v6/reproduction/dataset_metadata_audit.csv", index=False)
    print(verified.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
