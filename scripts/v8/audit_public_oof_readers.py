"""Verify public OOF prediction archives against their declared fold manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute standard 18-class metrics from row-aligned logits."""
    probs = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    pred = probs.argmax(axis=1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(y, pred, labels=np.arange(len(LABELS)), average="macro")
        ),
        "log_loss": float(log_loss(y, probs, labels=np.arange(len(LABELS)))),
    }


def audit_utkarsh(root: Path, train: pd.DataFrame, y: np.ndarray) -> dict:
    """Verify explicit five-fold logits/index files for the Qwen3-8B reader."""
    root = root / "ntl_lora_v3"
    config = json.loads((root / "blend.json").read_text(encoding="utf-8"))
    if config["labels"] != LABELS:
        raise ValueError("Utkarsh artifact class order differs from canonical")
    fold_ids = np.load(root / "folds.npy", allow_pickle=False)
    logits_path = root / "lora_oof_logits.npy"
    full_logits = np.load(logits_path, allow_pickle=False)
    if fold_ids.shape != (len(train),) or full_logits.shape != (len(train), 18):
        raise ValueError("Unexpected Utkarsh fold or OOF array shape")
    if set(np.unique(fold_ids)) != set(range(5)):
        raise ValueError("Utkarsh fold IDs must be 0 through 4")
    for rows in train.groupby("prompt_id", sort=False).indices.values():
        if len(np.unique(fold_ids[rows])) != 1:
            raise ValueError("Utkarsh split divides a prompt group")

    reassembled = np.full_like(full_logits, np.nan)
    fold_sizes = []
    for fold in range(5):
        folder = root / f"stage2_{fold}"
        valid_idx = np.load(folder / "valid_idx.npy", allow_pickle=False)
        valid_logits = np.load(folder / "valid_logits.npy", allow_pickle=False)
        expected = np.flatnonzero(fold_ids == fold)
        if not np.array_equal(np.sort(valid_idx), expected):
            raise ValueError(f"Utkarsh fold {fold} indices disagree with folds.npy")
        if valid_logits.shape != (len(valid_idx), len(LABELS)):
            raise ValueError(f"Utkarsh fold {fold} logits have an unexpected shape")
        reassembled[valid_idx] = valid_logits
        fold_sizes.append(len(valid_idx))
    np.testing.assert_allclose(reassembled, full_logits, rtol=0, atol=0)
    return {
        "status": "fold_indices_and_row_alignment_verified",
        "dataset": "utkarshkviim/ntl-lora-v3-qwen3-artifacts",
        "license_declared": "Apache-2.0",
        "rows": len(train),
        "prompt_groups": int(train["prompt_id"].nunique()),
        "fold_sizes": fold_sizes,
        "class_order_matches": True,
        "oof_logits_sha256": file_sha256(logits_path),
        "stage2_logits_reassemble_exactly": True,
        "metrics": metrics(full_logits, y),
        "reported_cv": config["cv"],
        "limitations": [
            "External training pool provenance needs review before deployment.",
            "No V7 OOF probabilities are available to measure complementarity.",
        ],
    }


def audit_lightning(
    root: Path, train_path: Path, train: pd.DataFrame, y: np.ndarray
) -> dict:
    """Verify the nested group-fold plan and the public ensemble predictions."""
    manifest_path = root / "bundle_manifest.json"
    plan_path = root / "fold_plan.json"
    report_path = root / "nested_report.json"
    predictions_path = root / "oof_predictions.npz"
    train_digest = file_sha256(train_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not (train_digest == manifest["train_sha256"] == plan["train_sha256"] == report["train_sha256"]):
        raise ValueError("Lightning OOF artifact train checksum does not match official train.csv")
    with np.load(predictions_path, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        classes = archive["classes"].astype(str).tolist()
        if not np.array_equal(ids, train["id"].to_numpy(dtype=str)):
            raise ValueError("Lightning OOF row IDs/order do not match official train")
        if classes != LABELS or classes != manifest["classes"]:
            raise ValueError("Lightning OOF class ordering differs from canonical")
        arrays = {key: archive[key] for key in ("nested", "nested_calibrated", "reference")}
        component_names = archive["component_names"].astype(str).tolist()

    group_ids = train["prompt_id"].to_numpy()
    outer_coverage = np.zeros(len(train), dtype=np.int8)
    outer_sizes = []
    for outer in range(5):
        fit = np.asarray(plan["jobs"][f"outer{outer}"]["fit"], dtype=np.int64)
        valid = np.asarray(plan["jobs"][f"outer{outer}"]["valid"], dtype=np.int64)
        if set(group_ids[fit]) & set(group_ids[valid]):
            raise ValueError(f"Lightning outer fold {outer} splits a prompt group")
        outer_coverage[valid] += 1
        outer_sizes.append(len(valid))
        for inner_name in plan["outer_inner"][f"outer{outer}"]:
            inner_fit = np.asarray(plan["jobs"][inner_name]["fit"], dtype=np.int64)
            inner_valid = np.asarray(plan["jobs"][inner_name]["valid"], dtype=np.int64)
            if set(group_ids[inner_fit]) & set(group_ids[inner_valid]):
                raise ValueError(f"Lightning inner split {inner_name} overlaps prompts")
            if set(group_ids[inner_valid]) & set(group_ids[valid]):
                raise ValueError(f"Lightning inner split {inner_name} touches outer validation")
    if not np.all(outer_coverage == 1):
        raise ValueError("Lightning outer folds do not cover every row exactly once")

    replay: dict[str, dict[str, float]] = {}
    for name, values in arrays.items():
        scenario_metrics = {}
        for scenario_index, scenario in enumerate(("1", "3", "6")):
            logits = np.asarray(values[scenario_index], dtype=np.float64)
            if logits.shape != (len(train), len(LABELS)) or not np.isfinite(logits).all():
                raise ValueError(f"Lightning {name} scenario {scenario} has invalid logits")
            scenario_metrics[scenario] = metrics(logits, y)
        replay[name] = scenario_metrics

    report_names = {
        "nested": "nested_candidate",
        "nested_calibrated": "nested_calibrated_candidate",
        "reference": "fixed_reference",
    }
    for name, report_name in report_names.items():
        for scenario in ("1", "3", "6"):
            actual = replay[name][scenario]["balanced_accuracy"]
            expected = report["scenario_scores"][report_name][scenario]
            if abs(actual - expected) > 1e-10:
                raise ValueError(f"Lightning replay differs from report: {name}/{scenario}")

    return {
        "status": "train_hash_ids_outer_inner_grouping_and_metrics_verified",
        "dataset": "lightningv08/ntl-olmo2-native24-final-inference-assets",
        "component": "ntl-oof-q35-heads",
        "component_license_declared": "Apache-2.0",
        "parent_dataset_license_category": "Other; component-specific notices retained",
        "train_sha256": train_digest,
        "rows": len(train),
        "prompt_groups": int(train["prompt_id"].nunique()),
        "classes": len(LABELS),
        "outer_fold_sizes": outer_sizes,
        "outer_coverage_exactly_once": True,
        "outer_validation_prompt_overlap": 0,
        "inner_validation_excluded_from_outer_validation": True,
        "oof_archive_sha256": file_sha256(predictions_path),
        "component_count": len(component_names),
        "replayed_metrics": replay,
        "publisher_reported_scores": report["scenario_scores"],
        "limitations": [
            "Publisher-reported public score is 0.516 and is not an LLMPrint result.",
            "No V7 OOF probabilities are available for a leakage-safe blend test.",
            "The aggregate dataset has mixed component licenses; use only the audited component and retain notices.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--utkarsh-dir", type=Path)
    parser.add_argument("--lightning-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = pd.read_csv(args.train_csv, dtype={"id": str})
    if train["id"].duplicated().any() or train["prompt_id"].isna().any():
        raise ValueError("Official training IDs must be unique and prompt IDs present")
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    if set(train["model"].unique()) != set(LABELS):
        raise ValueError("Training labels do not match the canonical taxonomy")
    y = train["model"].map(label_to_id).to_numpy(dtype=np.int64)

    result = {
        "train_sha256": file_sha256(args.train_csv),
        "rows": len(train),
        "prompt_groups": int(train["prompt_id"].nunique()),
        "readers": {},
    }
    if args.utkarsh_dir:
        result["readers"]["utkarsh_qwen3_lora"] = audit_utkarsh(args.utkarsh_dir, train, y)
    if args.lightning_dir:
        result["readers"]["lightning_nested_qwen_ensemble"] = audit_lightning(
            args.lightning_dir, args.train_csv, train, y
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
