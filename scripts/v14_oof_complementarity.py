"""Compare valid V12 grouped OOF probabilities against the archived V5 OOF."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/v12/qwen_features/v12_features"
V5_PATH = ROOT / "artifacts/v6/predictions/v5_original.csv"
REPORT = ROOT / "reports/v14"
LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]


def bootstrap_delta(y: np.ndarray, a: np.ndarray, b: np.ndarray,
                   groups: np.ndarray, seed: int = 1401,
                   reps: int = 3000) -> tuple[float, float]:
    """Paired prompt-cluster bootstrap interval for BA(b)-BA(a)."""
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(seed)
    deltas = np.empty(reps)
    for i in range(reps):
        ids = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        deltas[i] = balanced_accuracy_score(y[ids], b[ids]) - balanced_accuracy_score(y[ids], a[ids])
    return tuple(np.quantile(deltas, [0.025, 0.975]))


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    aligned = np.load(FEATURES / "oof_alignment.npz", allow_pickle=True)
    ids = aligned["ids"].astype(str)
    groups = aligned["prompt_ids"].astype(str)
    source_labels = aligned["class_order"].astype(str)
    y_source = aligned["labels"].astype(int)
    y = np.array([LABELS.index(source_labels[i]) for i in y_source])
    v5 = pd.read_csv(V5_PATH, dtype={"id": str})
    assert np.array_equal(ids, v5.id.to_numpy())
    assert set(v5.columns[1:]) == set(LABELS)
    folds = pd.read_csv(ROOT / "data/splits/grouped_folds.csv", dtype={"id": str}).set_index("id").loc[ids]
    assert np.array_equal(folds.prompt_id.astype(str).to_numpy(), groups)
    assert np.array_equal(folds.fold.to_numpy(), aligned["fold_id"])
    assert hashlib.sha256((ROOT / "data/raw/train.csv").read_bytes()).hexdigest() == "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
    pv5 = v5[LABELS].to_numpy(np.float64)
    pv5 /= pv5.sum(axis=1, keepdims=True)
    class_cols = [int(np.flatnonzero(source_labels == label)[0]) for label in LABELS]
    sources = {
        "v5_oof": pv5,
        "qwen_layer02_oof": np.load(FEATURES / "layer02_mean_oof.npy", allow_pickle=False)[:, class_cols],
        "qwen_likelihood_oof": np.load(FEATURES / "likelihood_only_oof.npy", allow_pickle=False)[:, class_cols],
    }
    for p in sources.values():
        assert p.shape == (len(y), len(LABELS)) and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)
    preds = {name: p.argmax(1) for name, p in sources.items()}
    rows = []
    for name, pred in preds.items():
        rows.append({"reader": name, "balanced_accuracy": balanced_accuracy_score(y, pred),
                     "top2": np.mean(np.any(np.argsort(sources[name], axis=1)[:, -2:] == y[:, None], axis=1)),
                     "top3": np.mean(np.any(np.argsort(sources[name], axis=1)[:, -3:] == y[:, None], axis=1)),
                     "error_overlap_with_v5": np.mean((pred != y) & (preds["v5_oof"] != y)),
                     "corrected_v5_errors": int(np.sum((preds["v5_oof"] != y) & (pred == y))),
                     "introduced_errors": int(np.sum((preds["v5_oof"] == y) & (pred != y)))})
    blends = []
    for secondary in ("qwen_layer02_oof", "qwen_likelihood_oof"):
        for method in ("arithmetic", "geometric"):
            for strength in (0.1, 0.25, 0.5):
                if method == "arithmetic":
                    p = (1-strength)*pv5 + strength*sources[secondary]
                else:
                    p = np.exp((1-strength)*np.log(np.clip(pv5, 1e-12, 1)) + strength*np.log(np.clip(sources[secondary], 1e-12, 1)))
                    p /= p.sum(axis=1, keepdims=True)
                pred = p.argmax(1)
                low, high = bootstrap_delta(y, preds["v5_oof"], pred, groups)
                blends.append({"secondary": secondary, "method": method, "strength": strength,
                               "balanced_accuracy": balanced_accuracy_score(y, pred),
                               "delta_vs_v5": balanced_accuracy_score(y, pred)-balanced_accuracy_score(y, preds["v5_oof"]),
                               "paired_prompt_bootstrap_low": low, "paired_prompt_bootstrap_high": high,
                               "corrected_v5_errors": int(np.sum((preds["v5_oof"] != y) & (pred == y))),
                               "introduced_errors": int(np.sum((preds["v5_oof"] == y) & (pred != y)))})
    pd.DataFrame(rows).to_csv(REPORT / "oof_complementarity.csv", index=False)
    pd.DataFrame(blends).to_csv(REPORT / "oof_blend_results.csv", index=False)
    manifest = {"official_train_sha256": hashlib.sha256((ROOT / "data/raw/train.csv").read_bytes()).hexdigest(),
                "rows": len(ids), "prompt_groups": len(np.unique(groups)), "classes": len(LABELS),
                "fold_manifest_aligned": True, "v5_oof_sha256": hashlib.sha256(V5_PATH.read_bytes()).hexdigest(),
                "qwen_oof_files": {n: hashlib.sha256((FEATURES / f).read_bytes()).hexdigest() for n, f in
                                   [("layer02", "layer02_mean_oof.npy"), ("likelihood", "likelihood_only_oof.npy")]}}
    (REPORT / "oof_alignment_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(blends).to_string(index=False))


if __name__ == "__main__":
    main()
