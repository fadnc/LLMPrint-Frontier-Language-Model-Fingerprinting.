import csv
import json
from datetime import UTC, datetime
from pathlib import Path

report = Path("reports/kaggle")
state = json.loads((report / "deployment_state.json").read_text())
config = json.loads(Path("configs/kaggle/deployment.json").read_text())
manifest = {
    "release": "v2_2",
    "verified_release_commit": "fd094a4",
    "kaggle_cli": "2.2.5",
    "kaggle_sdk": "0.1.39",
    "owner": config["owner"],
    "competition": config["competition"],
    "datasets": state["datasets"],
    "notebook_configuration": config["notebooks"],
    "internet_enabled": False,
    "gpu_accelerator": "NvidiaTeslaT4",
    "submission_order": list("ABCD"),
}
(report / "deployment_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
)


def registry(name, records, fields):
    with (report / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("key", *fields), extrasaction="ignore"
        )
        writer.writeheader()
        for key, record in records.items():
            writer.writerow({"key": key, **record})


registry(
    "dataset_registry.csv",
    state["datasets"],
    (
        "ref",
        "url",
        "id",
        "version",
        "status",
        "files",
        "verified_download_bytes",
        "manifest_sha256",
    ),
)
registry(
    "notebook_registry.csv",
    state["notebooks"],
    ("ref", "version", "status", "outputs", "code_sha256", "retries"),
)
registry(
    "submission_history.csv",
    state["submissions"],
    ("ref", "date", "description", "status", "publicScore", "privateScore"),
)

lines = [
    "# Kaggle deployment record",
    "",
    f"Updated {datetime.now(UTC).isoformat()}. Kaggle CLI 2.2.5 with SDK 0.1.39 authenticated as `fad1928` and listed the account as an entrant in Name That LLM.",
    "",
    "| Dataset | ID | Version | Files | Verified downloaded bytes | Manifest SHA-256 | Status |",
    "|---|---:|---:|---:|---:|---|---|",
]
for item in state["datasets"].values():
    lines.append(
        f"| [{item['ref']}]({item.get('url', '')}) | {item.get('id', '')} | "
        f"{item.get('version', 1)} | {item.get('files', '')} | "
        f"{item.get('verified_download_bytes', '')} | `{item.get('manifest_sha256', '')}` | {item['status']} |"
    )
lines += ["", "| Notebook | Version | Accelerator | Status |", "|---|---:|---|---|"]
for kind, item in state["notebooks"].items():
    ref = item["ref"]
    accelerator = item.get(
        "accelerator", "CPU" if kind == "A" else "T4 (Kaggle GPU configuration)"
    )
    lines.append(
        f"| [{ref}](https://www.kaggle.com/code/{ref}) | {item.get('version', '')} | "
        f"{accelerator} | {item['status']} |"
    )
lines += [
    "",
    "| Variant | Local BA | Public score | Submission | Status |",
    "|---|---:|---:|---:|---|",
    "| V1 | 34.56% | 0.348 | 59567909 | Historical complete |",
]
for variant, metric in (
    ("A", 37.38),
    ("B", 40.23),
    ("C", 40.67),
    ("D", 46.60),
    ("E", 44.60),
    ("V3", 44.82),
    ("V31A", 45.34),
    ("V4", 42.04),
):
    row = state["submissions"].get(variant, {})
    lines.append(
        f"| {variant} | {metric:.2f}% | {row.get('publicScore', '')} | {row.get('ref', '')} | {row.get('status', 'Pending')} |"
    )
if state.get("last_error"):
    lines += ["", "## Last recorded error", "", "```text", state["last_error"], "```"]
scored = [
    (float(row["publicScore"]), variant)
    for variant, row in state["submissions"].items()
    if row.get("publicScore")
]
if scored:
    score, variant = max(scored)
    lines += [
        "",
        (
            f"Variant {variant} has the highest recorded public score, "
            f"**{score:.3f}** ({score - 0.348:+.3f} versus V1)."
        ),
    ]
diagnostics = report / "runtime_comparison.csv"
if diagnostics.is_file():
    with diagnostics.open() as file:
        rows = list(csv.DictReader(file))
    lines += [
        "",
        "## Remote Variant D diagnostic",
        "",
        "| Rows | Inference seconds | Peak RSS GiB | Peak reserved VRAM MiB |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["variant"] == "D":
            lines.append(
                f"| {row['rows']} | {float(row['estimated_variant_seconds']):.2f} | "
                f"{int(row['peak_rss_bytes']) / 2**30:.2f} | "
                f"{float(row['gpu_peak_reserved']) / 2**20:.0f} |"
            )
lines += [
    "",
    (
        "The three dataset version numbers were verified as 1. The original diagnostic "
        "failed in Papermill because its notebook lacked a named kernelspec. The staged "
        "version 2 added Python 3 metadata and passed. Each production upload uses that metadata."
    ),
    "",
    (
        "Dataset staging on Windows initially failed in the CLI's resumable upload "
        "cache when given a relative path. Running the CLI inside each staging directory "
        "resolved that error. The earlier V2 and V2.1 hidden-rerun tracebacks remain unavailable."
    ),
    "",
    (
        "Local verification passed 17 unit tests. To run or resume the same deployment, "
        "see [Kaggle automation](../../docs/KAGGLE_AUTOMATION.md)."
    ),
]
lines += [
    "",
    "The diagnostic never enters the submission queue. A production version advances only when its preceding variant has returned a score.",
    "",
    (
        "The official competition pages retrieved through the Kaggle SDK allow publicly "
        "available pretrained models and require offline notebooks, a nine-hour runtime limit, "
        "and a Parquet output. The rules do not prohibit comparing unlabeled test passages "
        "within a batch. Variant D uses only the mounted test texts for those comparisons. "
        "[Competition rules](https://www.kaggle.com/competitions/name-that-llm/rules)"
    ),
    "",
]
(report / "deployment_report.md").write_text("\n".join(lines), encoding="utf-8")
