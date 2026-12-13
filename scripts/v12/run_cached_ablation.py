"""Run additional fold-local probes over the completed V12 feature cache."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "artifacts/v12/qwen_features/v12_features"
REPORT_DIR = ROOT / "reports/v12"


def main() -> None:
    train_path = ROOT / "data/raw/train.csv"
    digest = hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert digest == "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
    train = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str})
    meta = pd.read_parquet(FEATURE_DIR / "row_metadata.parquet")
    assert np.array_equal(train.id.to_numpy(), meta.id.to_numpy())
    folds = pd.read_csv(ROOT / "data/splits/grouped_folds.csv", dtype={"id": str})
    folds = folds.set_index("id").loc[train.id]
    assert np.array_equal(train.prompt_id.to_numpy(), folds.prompt_id.to_numpy())
    # Use the pinned canonical class order and reject accidental label-order drift.
    from sys import path

    path.insert(0, str(ROOT / "src"))
    from llmprint.constants import MODEL_LABELS

    labels = pd.Index(MODEL_LABELS)
    y = labels.get_indexer(train.model)
    fold_id = folds.fold.to_numpy(dtype=np.int8)
    groups = train.prompt_id.to_numpy()
    for fold in np.unique(fold_id):
        tr, va = fold_id != fold, fold_id == fold
        assert not set(groups[tr]) & set(groups[va])
        assert set(y[tr]) == set(range(18)) and set(y[va]) == set(range(18))

    pooled = np.load(FEATURE_DIR / "pooled.partial.npy", mmap_mode="r")
    likelihood = np.load(FEATURE_DIR / "likelihood.partial.npy", mmap_mode="r")
    assert pooled.shape == (2699, 8, 4, 4096)
    assert likelihood.shape == (2699, 31)

    def normalized_depths(indices: np.ndarray) -> np.ndarray:
        values = np.asarray(pooled[indices, :, 0, :], dtype=np.float32)
        norms = np.linalg.norm(values, axis=2, keepdims=True).clip(min=1e-12)
        return (values / norms).reshape(len(indices), -1)

    configs = []
    # Predefined compact likelihood views, with the three metadata fields excluded.
    configs.extend(
        [
            ("likelihood_nll_14", lambda ix: likelihood[ix, :14], "lr"),
            ("likelihood_entropy_7", lambda ix: likelihood[ix, 14:21], "lr"),
            ("likelihood_rank_7", lambda ix: likelihood[ix, 21:28], "lr"),
            ("likelihood_all_28", lambda ix: likelihood[ix, :28], "lr"),
        ]
    )
    # A05: independently L2-normalize each depth vector before concatenation.
    configs.append(
        (
            "multidepth_l2mean_pca128_lr",
            normalized_depths,
            "normalized_pca_lr",
        )
    )
    # A07/A08 controls on a lower-dimensional, fold-local PCA representation.
    configs.extend(
        [
            (
                "multidepth_mean_pca64_mlp",
                lambda ix: np.asarray(pooled[ix, :, 0, :], dtype=np.float32).reshape(len(ix), -1),
                "pca_mlp",
            ),
            (
                "multidepth_mean_pca64_shrinkage_lda",
                lambda ix: np.asarray(pooled[ix, :, 0, :], dtype=np.float32).reshape(len(ix), -1),
                "pca_lda",
            ),
        ]
    )

    rows = []
    with threadpool_limits(limits=2):
        for name, get_x, kind in configs:
            oof = np.zeros((len(y), len(MODEL_LABELS)), dtype=np.float32)
            for fold in np.unique(fold_id):
                tr, va = fold_id != fold, fold_id == fold
                xtr = np.asarray(get_x(np.flatnonzero(tr)), dtype=np.float32)
                xva = np.asarray(get_x(np.flatnonzero(va)), dtype=np.float32)
                if kind == "lr":
                    estimator = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            C=0.1,
                            max_iter=1500,
                            class_weight="balanced",
                            solver="lbfgs",
                        ),
                    )
                elif kind == "normalized_pca_lr":
                    estimator = make_pipeline(
                        Normalizer(norm="l2"),
                        StandardScaler(),
                        PCA(n_components=128, svd_solver="randomized", random_state=42),
                        LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced"),
                    )
                elif kind == "pca_mlp":
                    estimator = make_pipeline(
                        StandardScaler(),
                        PCA(n_components=64, svd_solver="randomized", random_state=42),
                        MLPClassifier(
                            hidden_layer_sizes=(128,),
                            alpha=0.01,
                            learning_rate_init=0.0005,
                            max_iter=180,
                            early_stopping=False,
                            random_state=42 + fold,
                        ),
                    )
                else:
                    estimator = make_pipeline(
                        StandardScaler(),
                        PCA(n_components=64, svd_solver="randomized", random_state=42),
                        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                    )
                estimator.fit(xtr, y[tr])
                classifier = estimator[-1]
                p = estimator.predict_proba(xva)
                oof[np.ix_(np.flatnonzero(va), classifier.classes_.astype(int))] = p
                print(name, "fold", int(fold), "BA", round(balanced_accuracy_score(y[va], p.argmax(1)), 4))
            oof /= np.maximum(oof.sum(axis=1, keepdims=True), 1e-12)
            pred = oof.argmax(1)
            rows.append(
                {
                    "experiment": name,
                    "balanced_accuracy": balanced_accuracy_score(y, pred),
                    "macro_f1": f1_score(y, pred, average="macro"),
                    "rows": len(y),
                    "classes": 18,
                    "groups": int(train.prompt_id.nunique()),
                    "fold_protocol": "exact_archived_seed42_grouped_folds",
                    "status": "completed_exploratory_fold_local",
                }
            )
            np.save(FEATURE_DIR / f"{name}_oof.npy", oof)
    out = pd.DataFrame(rows)
    out.to_csv(REPORT_DIR / "cached_head_ablation.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
