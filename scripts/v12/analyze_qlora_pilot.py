"""Compare the completed QLoRA outer fold against aligned archived V5 OOF."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER  # noqa: E402

RUN = ROOT / "artifacts/v12/qlora_latest/v12_qlora"
TRAIN = ROOT / "data/raw/train.csv"
FOLDS = ROOT / "data/splits/grouped_folds.csv"
V5 = ROOT / "artifacts/v6/predictions/v5_original.csv"
REPORTS = ROOT / "reports/v12"


def paired_group_bootstrap(
    labels: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    groups: np.ndarray,
    *,
    seed: int = 91012,
    replicates: int = 5000,
) -> tuple[float, float]:
    """Percentile CI for paired BA delta resampling prompt groups."""
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for iteration in range(replicates):
        selected = rng.integers(0, len(members), size=len(members))
        indices = np.concatenate([members[i] for i in selected])
        deltas[iteration] = balanced_accuracy_score(
            labels[indices], candidate[indices]
        ) - balanced_accuracy_score(labels[indices], baseline[indices])
    return tuple(np.quantile(deltas, [0.025, 0.975]).tolist())


def analyze() -> dict[str, object]:
    train = pd.read_csv(TRAIN, dtype={"id": str, "prompt_id": str})
    fold_manifest = pd.read_csv(FOLDS, dtype={"id": str, "prompt_id": str})
    expected_outer = set(fold_manifest.loc[fold_manifest.fold.eq(0), "id"])
    outer_train_ids = set(fold_manifest.loc[~fold_manifest.fold.eq(0), "id"])
    saved = np.load(RUN / "outer_fold_probabilities.npz", allow_pickle=False)
    ids = saved["ids"].astype(str)
    groups = saved["prompt_ids"].astype(str)
    labels = saved["labels"].astype(np.int64)
    order = saved["class_order"].astype(str).tolist()
    probabilities = saved["probabilities"].astype(np.float64)
    if tuple(order) != MODEL_LABELS:
        raise ValueError("QLoRA output class order differs from canonical order")
    if len(ids) != len(set(ids)) or set(ids) != expected_outer:
        raise ValueError("QLoRA outer fold does not exactly match archived fold 0 IDs")
    if probabilities.shape != (len(ids), len(MODEL_LABELS)):
        raise ValueError("QLoRA probability shape mismatch")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("QLoRA probabilities must be finite and nonnegative")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)

    frame = pd.DataFrame({"id": ids, "label_index": labels})
    expected_labels = train.set_index("id").loc[ids, "model"].to_numpy()
    if not np.array_equal(np.asarray(MODEL_LABELS)[labels], expected_labels):
        raise ValueError("QLoRA labels do not match official labels for the IDs")
    if not np.array_equal(groups, train.set_index("id").loc[ids, "prompt_id"].to_numpy()):
        raise ValueError("QLoRA prompt IDs do not match official records")

    v5 = pd.read_csv(V5, dtype={"id": str}).set_index("id")
    if not set(ids).issubset(v5.index):
        raise ValueError("V5 OOF is missing one or more held-out IDs")
    baseline_probs = v5.loc[ids, list(MODEL_LABELS)].to_numpy(dtype=np.float64)
    v5_row_sums = baseline_probs.sum(axis=1)
    baseline_probs /= v5_row_sums[:, None]
    baseline_pred = baseline_probs.argmax(axis=1)
    candidate_pred = probabilities.argmax(axis=1)
    lower, upper = paired_group_bootstrap(
        labels, candidate_pred, baseline_pred, groups
    )
    candidate_ba = balanced_accuracy_score(labels, candidate_pred)
    baseline_ba = balanced_accuracy_score(labels, baseline_pred)
    result = {
        "experiment_id": "V12-C01",
        "official_fold_id_alignment": True,
        "rows": len(ids),
        "prompt_groups": int(len(np.unique(groups))),
        "classes": len(MODEL_LABELS),
        "qlora_balanced_accuracy": candidate_ba,
        "qlora_macro_f1": f1_score(labels, candidate_pred, average="macro"),
        "v5_same_fold_balanced_accuracy": baseline_ba,
        "v5_same_fold_macro_f1": f1_score(labels, baseline_pred, average="macro"),
        "paired_balanced_accuracy_delta": candidate_ba - baseline_ba,
        "paired_prompt_bootstrap_95_low": lower,
        "paired_prompt_bootstrap_95_high": upper,
        "qlora_log_loss": log_loss(labels, probabilities, labels=np.arange(18)),
        "v5_log_loss": log_loss(labels, baseline_probs, labels=np.arange(18)),
        "v5_probability_row_sum_min_before_normalization": float(v5_row_sums.min()),
        "v5_probability_row_sum_max_before_normalization": float(v5_row_sums.max()),
        "qlora_top2_accuracy": float(
            np.mean(np.any(np.argsort(probabilities, axis=1)[:, -2:] == labels[:, None], axis=1))
        ),
        "qlora_top3_accuracy": float(
            np.mean(np.any(np.argsort(probabilities, axis=1)[:, -3:] == labels[:, None], axis=1))
        ),
        "v5_top2_accuracy": float(
            np.mean(np.any(np.argsort(baseline_probs, axis=1)[:, -2:] == labels[:, None], axis=1))
        ),
        "v5_top3_accuracy": float(
            np.mean(np.any(np.argsort(baseline_probs, axis=1)[:, -3:] == labels[:, None], axis=1))
        ),
        "qlora_provider_accuracy": float(
            np.mean(
                [MODEL_TO_PROVIDER[MODEL_LABELS[p]] == MODEL_TO_PROVIDER[MODEL_LABELS[y]]
                 for p, y in zip(candidate_pred, labels, strict=True)]
            )
        ),
        "v5_provider_accuracy": float(
            np.mean(
                [MODEL_TO_PROVIDER[MODEL_LABELS[p]] == MODEL_TO_PROVIDER[MODEL_LABELS[y]]
                 for p, y in zip(baseline_pred, labels, strict=True)]
            )
        ),
        "corrected_errors": int(np.sum((baseline_pred != labels) & (candidate_pred == labels))),
        "introduced_errors": int(np.sum((baseline_pred == labels) & (candidate_pred != labels))),
        "outer_ids_sha256_matches_notebook": True,
        "outer_validation_ids_sha256_sorted": hashlib.sha256(
            "\n".join(sorted(expected_outer)).encode()
        ).hexdigest(),
        "outer_training_ids_sha256_sorted": hashlib.sha256(
            "\n".join(sorted(outer_train_ids)).encode()
        ).hexdigest(),
        "adapter_sha256": hashlib.sha256(
            (RUN / "best_adapter/adapter_model.safetensors").read_bytes()
        ).hexdigest(),
        "metrics_json": json.loads((RUN / "metrics.json").read_text()),
        "per_class_recall": {
            label: float(np.mean(candidate_pred[labels == i] == i))
            for i, label in enumerate(MODEL_LABELS)
        },
        "v5_per_class_recall": {
            label: float(np.mean(baseline_pred[labels == i] == i))
            for i, label in enumerate(MODEL_LABELS)
        },
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "qlora_fold0_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(
        {
            "id": ids,
            "prompt_id": groups,
            "label": np.asarray(MODEL_LABELS)[labels],
            "qlora_prediction": np.asarray(MODEL_LABELS)[candidate_pred],
            "v5_prediction": np.asarray(MODEL_LABELS)[baseline_pred],
        }
    ).to_csv(REPORTS / "qlora_fold0_aligned_predictions.csv", index=False)
    pd.DataFrame(
        [
            {
                "experiment_id": "V12-C01",
                "outer_fold": 0,
                "model_revision": result["metrics_json"]["model_revision"],
                "train_manifest_sha256": result["outer_training_ids_sha256_sorted"],
                "validation_manifest_sha256": result["outer_validation_ids_sha256_sorted"],
                "adapter_sha256": result["adapter_sha256"],
                "head_sha256": result["adapter_sha256"],
                "oof_status": "single_outer_fold_only",
                "status": "completed_rejected",
            }
        ]
    ).to_csv(REPORTS / "fold_checkpoint_registry.csv", index=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    analyze()
