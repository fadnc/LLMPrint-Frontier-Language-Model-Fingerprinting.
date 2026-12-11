"""Create reproducibility, eligibility and state reports for V6-R/H/G."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(".")
REPORT = Path("reports/v6/reproduction")
DATASET_AUDIT = REPORT / "dataset_metadata_audit.csv"
DEPENDENCIES = REPORT / "dependency_registry.csv"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to create an empty report: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_eligibility() -> None:
    datasets = pd.read_csv(DATASET_AUDIT)
    rows: list[dict[str, object]] = []
    for item in datasets.itertuples(index=False):
        known = str(item.license).lower() not in {"unknown", "other", "unverified"}
        rows.append(
            {
                "kind": "dataset",
                "identifier": item.identifier,
                "availability": item.availability,
                "declared_license": item.license,
                "bytes": int(item.total_bytes),
                "license_review": "declared; source-level terms still require review"
                if known
                else "BLOCKED: license field unknown/other",
                "training_provenance": "not independently verified",
                "fold_exclusion_evidence": "not available from source metadata",
                "decision": "eligible only after component-specific source and lineage review",
            }
        )
    dependencies = pd.read_csv(DEPENDENCIES)
    for kind in ("notebook", "model"):
        subset = dependencies.loc[dependencies.kind == kind]
        for item in subset.itertuples(index=False):
            rows.append(
                {
                    "kind": kind,
                    "identifier": item.identifier,
                    "availability": "version declared in supplied notebook metadata",
                    "declared_license": "not verified",
                    "bytes": "",
                    "license_review": "BLOCKED: inspect source's current license",
                    "training_provenance": "not independently verified",
                    "fold_exclusion_evidence": "not supplied; do not treat public predictions as OOF",
                    "decision": "reference only pending exact-version and provenance review",
                }
            )
    write_csv(REPORT / "artifact_eligibility.csv", rows)


def build_reader_status() -> None:
    reader_specs = [
        ("stylegram", "character/word n-gram linear ensemble", "comp_stack.py"),
        ("stylometry_lgb", "stylometry LightGBM", "comp_stack.py"),
        ("ultrabert", "UltraBERT-380M", "ntl660_readout.py"),
        ("q3_8b", "Qwen3-8B multi-layer reader", "comp_stack.py, gauss.py"),
        ("q25_7b", "Qwen2.5-7B reader", "comp_stack.py"),
        ("q3_4b", "Qwen3-4B reader", "comp_stack.py, gauss.py"),
        ("glm9b", "GLM-4-9B reader", "comp_stack.py, gauss.py"),
        ("debv3l", "DeBERTa-v3-large encoder reader", "comp_stack.py, gauss.py"),
        ("electl", "ELECTRA-large encoder reader", "comp_stack.py"),
        ("desk", "DeskLib detector reader", "comp_stack.py"),
        ("lora24_public", "Qwen3-8B public LoRA", "comp_stack.py, adapter.py"),
        ("lora24_seed7", "Qwen3-8B seed-7 LoRA", "comp_stack.py, adapter.py"),
        ("lora24_claude", "Qwen3-8B Claude LoRA", "comp_stack.py, adapter.py"),
        ("lora20_q25_instyle", "Qwen2.5-7B in-style LoRA", "comp_stack.py, adapter.py"),
        ("tokattn_q35", "Qwen3.5 token-attention head", "comp_stack.py"),
        ("tokattn_deb", "DeBERTa token-attention head", "comp_stack.py"),
    ]
    rows = []
    for name, implementation, source in reader_specs:
        rows.append(
            {
                "reader": name,
                "implementation": implementation,
                "source_modules": source,
                "balanced_accuracy": "",
                "macro_f1": "",
                "provider_accuracy": "",
                "top3": "",
                "log_loss": "",
                "runtime_seconds": "",
                "peak_gpu_memory": "",
                "evaluation_status": "BLOCKED_NOT_RUN",
                "reason": "large artifacts or missing fold-specific training exclusions; no valid reader OOF set",
            }
        )
    write_csv(REPORT / "reader_benchmarks.csv", rows)
    ablations = [
        {
            "component": "GLM token likelihood",
            "author_reported_result": "+0.0496 BA; GLM sibling 0.568 to 0.996",
            "independent_result": "see PB115 fold-local feature experiment; raw GGUF stage not reproduced",
            "status": "PARTIAL",
        },
        {
            "component": "sibling residual",
            "author_reported_result": "absolute local change under 0.002",
            "independent_result": "not measured",
            "status": "NOT_RUN",
        },
        {
            "component": "binary sibling classifiers",
            "author_reported_result": "absolute local change under 0.002",
            "independent_result": "not measured",
            "status": "NOT_RUN",
        },
        {
            "component": "typographic masks",
            "author_reported_result": "absolute local change under 0.002",
            "independent_result": "not measured",
            "status": "NOT_RUN",
        },
        {
            "component": "Sinkhorn batch calibration",
            "author_reported_result": "included in parent pipeline; isolated value not verified",
            "independent_result": "not measured",
            "status": "NOT_RUN",
        },
    ]
    write_csv(REPORT / "reference_ablation.csv", ablations)


def build_hybrid_reports() -> None:
    hybrid = Path("reports/v6/hybrid")
    hybrid.mkdir(parents=True, exist_ok=True)
    source = Path("reports/v6/training/pb115_likelihood_oof.csv")
    results = pd.read_csv(source)
    results.to_csv(hybrid / "likelihood_reproduction.csv", index=False)
    conditional = results.loc[results.experiment == "paired_61_glm_conditional"]
    conditional.to_csv(hybrid / "glm_specialist_results.csv", index=False)
    blend_rows = results.loc[
        results.experiment.str.startswith("v5_plus_pair_mass_mix_")
    ]
    blend_rows.to_csv(hybrid / "robustness_results.csv", index=False)
    calibration = blend_rows[
        [
            "environment",
            "experiment",
            "mix",
            "log_loss",
            "brier",
            "ece_10",
            "balanced_accuracy",
            "macro_f1",
        ]
    ]
    calibration.to_csv(hybrid / "calibration_results.csv", index=False)
    ranking = []
    for environment in sorted(blend_rows.environment.unique()):
        base = blend_rows.loc[
            (blend_rows.environment == environment) & (blend_rows.mix == 0.0)
        ].iloc[0]
        full = blend_rows.loc[
            (blend_rows.environment == environment) & (blend_rows.mix == 1.0)
        ].iloc[0]
        ranking.append(
            {
                "environment": environment,
                "candidate": "V5 + PB115 GLM-pair specialist, full mass-preserving correction",
                "v5_balanced_accuracy": base.balanced_accuracy,
                "candidate_balanced_accuracy": full.balanced_accuracy,
                "delta": full.balanced_accuracy - base.balanced_accuracy,
                "paired_ci_low": full.paired_prompt_bootstrap_delta_ci_low,
                "paired_ci_high": full.paired_prompt_bootstrap_delta_ci_high,
                "status": "LOCAL_EXPLORATORY_NOT_DEPLOYABLE",
                "blocker": "raw hidden-test GLM feature extraction, nested blend selection, and full-runtime/eligibility review pending",
            }
        )
    write_csv(hybrid / "candidate_ranking.csv", ranking)


def build_experiment_registry() -> None:
    rows = [
        (
            "V6-R00",
            "Reference notebook forensic audit",
            "COMPLETED",
            "notebook_forensic_audit.md",
        ),
        (
            "V6-R01",
            "Dependency availability and eligibility",
            "PARTIAL",
            "dataset_metadata_audit.csv; artifact_eligibility.csv",
        ),
        (
            "V6-R02",
            "Individual neural reader benchmarks",
            "BLOCKED",
            "reader_benchmarks.csv",
        ),
        (
            "V6-R03",
            "Reduced public reader ensemble",
            "BLOCKED",
            "reader_benchmarks.csv",
        ),
        (
            "V6-R04",
            "Full public reference reproduction",
            "BLOCKED",
            "reproduction_report.md",
        ),
        ("V6-H00", "V5 reproduction", "COMPLETED", "baseline_reproduction.md"),
        ("V6-H01", "PB115 feature audit", "COMPLETED", "../hybrid/pb115_audit.md"),
        (
            "V6-H02",
            "Fold-local likelihood classifiers and Kaggle grouped diagnostic",
            "COMPLETED",
            "../hybrid/likelihood_reproduction.csv; Kaggle PB115 diagnostic v2",
        ),
        (
            "V6-H03",
            "Raw GLM likelihood extraction",
            "BLOCKED",
            "../hybrid/pb115_audit.md",
        ),
        (
            "V6-H04",
            "V5 plus GLM likelihood",
            "EXPLORATORY",
            "../hybrid/robustness_results.csv",
        ),
        ("V6-H05", "V5 plus public readers", "BLOCKED", "../hybrid/final_report.md"),
        (
            "V6-H06",
            "Hybrid reader and likelihood ensemble",
            "BLOCKED",
            "../hybrid/final_report.md",
        ),
        (
            "V6-H07",
            "Queue and calibration ablations",
            "PARTIAL",
            "../hybrid/calibration_results.csv",
        ),
        (
            "V6-H08",
            "Robust candidate selection",
            "NOT_QUALIFIED",
            "../hybrid/candidate_ranking.csv",
        ),
        (
            "V6-G00",
            "Generative proxy feasibility",
            "BLOCKED",
            "../generative/feasibility_report.md",
        ),
        ("V6-G01", "Shared base likelihood", "NOT_STARTED", ""),
        (
            "V6-G02",
            "Claude model-specific LoRA pilot",
            "BLOCKED",
            "../generative/feasibility_report.md",
        ),
        (
            "V6-G03",
            "Generative likelihood features",
            "BLOCKED",
            "../generative/feasibility_report.md",
        ),
        (
            "V6-G04",
            "Source-held-out proxy evaluation",
            "BLOCKED",
            "../generative/feasibility_report.md",
        ),
        (
            "V6-G05",
            "Generative/discriminative fusion",
            "BLOCKED",
            "../generative/feasibility_report.md",
        ),
        (
            "V6-S01",
            "Multi-layer LUSR",
            "COMPLETED",
            "../training/layer_probe_results.csv",
        ),
        (
            "V6-S02",
            "Claude data scaling",
            "COMPLETED",
            "../training/data_scaling_results.csv",
        ),
        (
            "V6-S03",
            "Gemini specialist",
            "COMPLETED",
            "../training/gemini_specialist_results.csv",
        ),
    ]
    write_csv(
        Path("reports/v6/experiment_registry.csv"),
        [
            {
                "experiment_id": key,
                "experiment": label,
                "status": status,
                "report": report,
            }
            for key, label, status, report in rows
        ],
    )


def build_baseline_report() -> None:
    baseline = pd.read_csv("reports/v6/training/baseline_metrics.csv")
    lock = json.loads(
        Path("reports/v6/training/frozen_external_evaluation.json").read_text()
    )
    text = [
        "# V5 baseline reproduction and frozen V6 confirmation",
        "",
        (
            "V5's pinned release and exact class order were verified before the V6 experiments. "
            "All nine V6 canonical Parquet checksums match the acquisition manifest. "
            "The locked external set had zero normalized-text or prompt-overlap matches with the prior archived V5 source-evaluation cohorts."
        ),
        "",
        "## V5 archived environments",
        "",
        "| Environment | Balanced accuracy | Macro F1 | Provider accuracy |",
        "|---|---:|---:|---:|",
    ]
    for item in baseline.itertuples(index=False):
        text.append(
            f"| {item.environment} | {item.balanced_accuracy:.4f} | {item.macro_f1:.4f} | {item.provider_accuracy:.4f} |"
        )
    text.extend(
        [
            "",
            "The historical Kaggle V5 public score remains 0.409; this is a deployment score, not a fresh research holdout.",
            "",
            "## Frozen external confirmation (five-class Claude conditional task)",
            "",
            f"The frozen V6 Claude+Google candidate scored {lock['conditional_v6_ba']:.4f} BA and {lock['conditional_v6_f1']:.4f} macro F1 on {lock['rows']} Tier B Claude rows, compared with {lock['conditional_v5_ba']:.4f} BA for the V5 Claude specialist. The paired prompt-bootstrap interval for the BA difference is [{lock['paired_ci'][0]:.4f}, {lock['paired_ci'][1]:.4f}]. The cohort covers five Claude classes and 60 prompt ancestries; it is not an 18-class competition metric.",
            "",
            "This one-time cohort is separate from the prior archived cohorts by exact normalized text and prompt comparisons. It is external evidence, but it remains conditional on the audited source labels and is not a Kaggle hidden-test score.",
        ]
    )
    (REPORT / "baseline_reproduction.md").write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )


def update_state() -> None:
    state_path = Path("reports/kaggle/deployment_state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    ref = "fad1928/llmprint-v6-pb115-likelihood-diagnostic"
    result_path = Path("artifacts/v6/kaggle_pb115_v2/pb115_diagnostic_result.json")
    result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.exists()
        else None
    )
    status = "KernelWorkerStatus.COMPLETE" if result else "KernelWorkerStatus.RUNNING"
    state.setdefault("notebooks", {})["V6PB115diag"] = {
        "ref": ref,
        "url": f"https://www.kaggle.com/code/{ref}",
        "version": 2,
        "status": status,
        "visibility": "private",
        "accelerator": "CPU",
        "internet": False,
        "datasets": ["name-that-llm", "lumibee/ntl-prefixb-full-115"],
        "diagnostic_only": True,
        "version_1_error": "Expected PB115 at /kaggle/input/ntl-prefixb-full-115; corrected to owner-qualified mount path.",
        "result": result,
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    registry = Path("reports/kaggle/notebook_registry.csv")
    current = pd.read_csv(registry)
    current = current.loc[current.key != "V6PB115diag"]
    current = pd.concat(
        [
            current,
            pd.DataFrame(
                [
                    {
                        "key": "V6PB115diag",
                        "ref": ref,
                        "version": 2,
                        "status": status,
                        "outputs": "artifacts/v6/kaggle_pb115_v2" if result else "",
                        "code_sha256": hashlib.sha256(
                            Path(
                                "kaggle/v6_pb115_diag/pb115_diagnostic.ipynb"
                            ).read_bytes()
                        ).hexdigest(),
                        "retries": 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    current.to_csv(registry, index=False)


def main() -> None:
    build_eligibility()
    build_reader_status()
    build_hybrid_reports()
    build_experiment_registry()
    build_baseline_report()
    update_state()
    manifest = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "reference_notebook": {
            "path": "ntl-0730-queue-ramp.ipynb",
            "sha256": "5459295c87b43b8d4b11e586bb08b70e7c1e5d112c2608ddece410ac43d02e1e",
            "cells": 64,
            "extracted_modules": 18,
            "reported_public_score_range": [0.729, 0.730],
            "reported_scores_verified": False,
        },
        "pb115": json.loads(
            Path("reports/v6/training/pb115_likelihood_oof.json").read_text()
        ),
        "v5_release": json.loads(
            Path("reports/v6/training/execution_manifest.json").read_text()
        ),
        "external_confirmation": json.loads(
            Path("reports/v6/training/frozen_external_evaluation.json").read_text()
        ),
        "external_confirmation_protocol": {
            "labels_read_before_candidate_freeze": False,
            "labels_read_for_one_time_frozen_candidate_confirmation": True,
            "further_tuning_allowed_on_cohort": False,
        },
        "git": {
            "branch": "research/v6-public-reproduction",
            "base_checkpoint": "c07167f",
            "remote_push_performed": False,
        },
        "kaggle_identity": "fad1928 verified by kaggle kernels list --mine",
        "kaggle_submission_quota_remaining_at_check": 4,
        "new_submissions": 0,
        "private_diagnostic": {
            "ref": "fad1928/llmprint-v6-pb115-likelihood-diagnostic",
            "version": 2,
            "status": "COMPLETE"
            if Path(
                "artifacts/v6/kaggle_pb115_v2/pb115_diagnostic_result.json"
            ).exists()
            else "RUNNING",
            "url": "https://www.kaggle.com/code/fad1928/llmprint-v6-pb115-likelihood-diagnostic",
            "result": json.loads(
                Path(
                    "artifacts/v6/kaggle_pb115_v2/pb115_diagnostic_result.json"
                ).read_text()
            )
            if Path(
                "artifacts/v6/kaggle_pb115_v2/pb115_diagnostic_result.json"
            ).exists()
            else None,
        },
    }
    Path("reports/v6/execution_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
