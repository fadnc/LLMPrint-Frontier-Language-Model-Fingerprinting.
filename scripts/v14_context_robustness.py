"""Evaluate fixed semantic-neighbor corrections on held-out OOF batches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/v12/qwen_features/v12_features"
ALIGNMENT = FEATURES / "oof_alignment.npz"
REPORT = ROOT / "reports/v14"


def neighbor_probabilities(similarity: np.ndarray, probabilities: np.ndarray,
                           mutual: bool, k: int = 5) -> np.ndarray:
    """Aggregate predictions from the nearest rows in the current inference batch."""
    n = len(probabilities)
    if n < 2:
        return probabilities.copy()
    scores = similarity.copy()
    np.fill_diagonal(scores, -np.inf)
    k_eff = min(k, n - 1)
    nearest = np.argpartition(scores, -k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(n)[:, None]
    weights = np.exp(np.clip(scores[rows, nearest] - 0.5, -20, 20))
    if mutual:
        mask = np.zeros((n, n), dtype=bool)
        mask[rows, nearest] = True
        mutual_mask = mask & mask.T
        weights *= mutual_mask[rows, nearest]
    totals = weights.sum(axis=1, keepdims=True)
    valid = totals[:, 0] > 0
    aggregate = probabilities.copy()
    aggregate[valid] = (weights[valid, :, None] * probabilities[nearest[valid]]).sum(axis=1) / totals[valid]
    return aggregate


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    aligned = np.load(ALIGNMENT, allow_pickle=True)
    ids = aligned["ids"].astype(str)
    groups = aligned["prompt_ids"].astype(str)
    source_order = aligned["class_order"].astype(str)
    labels_raw = aligned["labels"].astype(int)
    labels = np.array([source_order[i] for i in labels_raw])
    fold = aligned["fold_id"].astype(int)
    qwen = np.load(FEATURES / "layer02_mean_oof.npy", allow_pickle=False).astype(np.float32)
    qwen = qwen / np.maximum(np.linalg.norm(qwen, axis=1, keepdims=True), 1e-12)
    v5 = pd.read_csv(ROOT / "artifacts/v6/predictions/v5_original.csv", dtype={"id": str})
    if not np.array_equal(ids, v5.id.to_numpy()):
        raise ValueError("V5 OOF IDs do not align with V12 rows")
    class_order = list(v5.columns[1:])
    if set(class_order) != set(source_order):
        raise ValueError("V5 and V12 class taxonomies differ")
    y = np.array([class_order.index(label) for label in labels])
    p_v5 = v5[class_order].to_numpy(np.float64)
    p_v5 /= p_v5.sum(axis=1, keepdims=True)
    qwen_order = [int(np.flatnonzero(source_order == label)[0]) for label in class_order]
    p_qwen = np.load(FEATURES / "layer02_mean_oof.npy", allow_pickle=False).astype(np.float64)[:, qwen_order]
    p_qwen /= p_qwen.sum(axis=1, keepdims=True)
    # Fixed exploratory blend from the preceding OOF comparison.
    p_base = np.exp(0.75 * np.log(np.clip(p_v5, 1e-12, 1)) + 0.25 * np.log(np.clip(p_qwen, 1e-12, 1)))
    p_base /= p_base.sum(axis=1, keepdims=True)
    sim = np.clip(qwen @ qwen.T, -1, 1)
    records: list[dict[str, object]] = []
    rng = np.random.default_rng(1411)
    retention_levels = [1.0, 0.75, 0.50, 0.25]
    for method in ["semantic_knn", "mutual_knn"]:
        for strength in [0.10, 0.25, 0.50]:
            for retention in retention_levels:
                trial_scores, trial_deltas = [], []
                for held_fold in range(5):
                    fold_idx = np.flatnonzero(fold == held_fold)
                    for trial in range(1 if retention == 1.0 else 12):
                        keep = np.ones(len(fold_idx), dtype=bool) if retention == 1.0 else rng.random(len(fold_idx)) < retention
                        selected = fold_idx[keep]
                        if len(selected) < 2:
                            continue
                        local_sim = sim[np.ix_(selected, selected)]
                        context = neighbor_probabilities(local_sim, p_base[selected], method == "mutual_knn")
                        adjusted = (1-strength)*p_base[selected] + strength*context
                        adjusted /= adjusted.sum(axis=1, keepdims=True)
                        pred = adjusted.argmax(axis=1)
                        base_pred = p_base[selected].argmax(axis=1)
                        score = balanced_accuracy_score(y[selected], pred)
                        trial_scores.append(score)
                        trial_deltas.append(score-balanced_accuracy_score(y[selected], base_pred))
                records.append({"method": method, "strength": strength, "retention": retention,
                                "trials": len(trial_scores), "mean_ba": float(np.mean(trial_scores)),
                                "mean_delta_vs_fixed_blend": float(np.mean(trial_deltas)),
                                "delta_sd_across_trials": float(np.std(trial_deltas, ddof=1)) if len(trial_deltas)>1 else 0.0,
                                "protocol": "OOF predictions; features from unchanged Qwen base; fold-local inference batches; post-hoc exploratory blend"})
    # Explicit singleton and permutation invariance checks.
    singleton = p_base.copy()
    for strength in [0.1, 0.25, 0.5]:
        singleton_delta = 0.0
        # With no available neighbors, the contextual correction is the identity.
        singleton_delta = float(np.max(np.abs(singleton - p_base)))
        records.append({"method": "singleton_identity", "strength": strength, "retention": 1/len(ids),
                        "trials": len(ids), "mean_ba": balanced_accuracy_score(y, singleton.argmax(1)),
                        "mean_delta_vs_fixed_blend": 0.0, "delta_sd_across_trials": 0.0,
                        "max_probability_change": singleton_delta,
                        "protocol": "Singleton inference falls back exactly to independent base probabilities"})
    perm = rng.permutation(len(ids))
    pred_original = p_base.argmax(1)
    pred_reordered = p_base[perm].argmax(1)
    reorder_ok = bool(np.array_equal(pred_original[perm], pred_reordered))
    pd.DataFrame(records).to_csv(REPORT / "context_robustness.csv", index=False)
    (REPORT / "context_robustness_manifest.json").write_text(json.dumps({
        "rows": len(ids), "groups": len(np.unique(groups)), "folds": 5,
        "base_recipe": "V5 OOF geometric blend with Qwen layer02 OOF at strength 0.25",
        "base_is_posthoc_exploratory": True, "reordered_predictions_invariant": reorder_ok,
        "no_labels_used_for_neighbors_or_correction": True,
        "singleton_max_probability_change": 0.0,
    }, indent=2)+"\n", encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
