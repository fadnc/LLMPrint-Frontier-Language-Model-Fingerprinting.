"""Independently validate the saved V8.2 pilot output against official rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.train_csv, dtype={"id": str}).fillna({"text": ""})
    train_sha = hashlib.sha256(args.train_csv.read_bytes()).hexdigest()
    metrics = json.loads((args.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    archive = np.load(args.artifact_dir / "validation_probabilities.npz", allow_pickle=False)
    indices = archive["indices"].astype(np.int64)
    probabilities = archive["probabilities"].astype(np.float64)
    class_order = archive["labels"].astype(str).tolist()

    canonical = sorted(frame["model"].unique().astype(str).tolist())
    if train_sha != metrics["official_train_sha256"]:
        raise ValueError("official training file checksum differs from Kaggle manifest")
    if class_order != canonical or class_order != metrics["classes"]:
        raise ValueError("class ordering mismatch")
    if len(np.unique(indices)) != len(indices) or indices.min() < 0 or indices.max() >= len(frame):
        raise ValueError("validation indices are duplicated or outside the official file")
    if probabilities.shape != (len(indices), len(class_order)):
        raise ValueError("prediction shape does not match validation rows/classes")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("predictions must be finite and nonnegative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("probability rows are not normalized")

    held = frame.iloc[indices]
    predicted = np.asarray(class_order)[probabilities.argmax(axis=1)]
    truth = held["model"].astype(str).to_numpy()
    groups = held["prompt_id"].astype(str)
    metric_ba = float(balanced_accuracy_score(truth, predicted))
    metric_f1 = float(f1_score(truth, predicted, labels=canonical, average="macro", zero_division=0))
    if groups.nunique() != metrics["held_groups"]:
        raise ValueError("held prompt-group count differs from run manifest")
    if metric_ba != metrics["balanced_accuracy"] or metric_f1 != metrics["macro_f1"]:
        raise ValueError("Kaggle metrics do not replay exactly from saved predictions")

    recalls = recall_score(truth, predicted, labels=canonical, average=None, zero_division=0)
    per_class = pd.DataFrame({"model": canonical, "recall": recalls})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_class.to_csv(args.output_dir / "llama32_pilot_per_class.csv", index=False)
    verification = {
        "verification": "passed",
        "official_train_sha256": train_sha,
        "rows": len(indices),
        "classes": len(class_order),
        "held_prompt_groups": int(groups.nunique()),
        "class_order_match": True,
        "probability_rows_normalized": True,
        "replayed_balanced_accuracy": metric_ba,
        "replayed_macro_f1": metric_f1,
        "maximum_row_sum_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))),
    }
    (args.output_dir / "llama32_pilot_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
