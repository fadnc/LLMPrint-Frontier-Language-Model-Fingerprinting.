"""Compare the published PB115 feature families on aligned grouped folds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics
from v6_baseline import data, partitions

from llmprint.constants import MODEL_LABELS
from llmprint.v6.likelihood import update_glm_probability_mass

DATA = Path("data/external/v6/raw/kaggle/ntl-prefixb-full-115")
GLM_LABELS = ("glm-5.3", "glm-5.3-flash")
OUTPUT = Path("reports/v6_1")
PREDICTIONS = Path("artifacts/v6/predictions")
SEED = 571
C = 0.1


def load_feature_families(official: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load ordered features and require row IDs to match official training."""
    raw: dict[str, pd.DataFrame] = {}
    for name in ("flash", "glm53"):
        frame = pd.read_csv(DATA / f"{name}_features.csv", dtype={"id": str})
        if not np.array_equal(frame["id"].to_numpy(), official.id.astype(str)):
            raise ValueError(f"{name} feature IDs do not exactly match official train")
        values = frame.drop(columns="id")
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{name} feature file has missing or non-finite values")
        raw[name] = values

    paired = pd.read_parquet(DATA / "paired_token_features.parquet")
    spec = json.loads((DATA / "spec.json").read_text(encoding="utf-8"))
    expected_order = spec["features_61"]
    if list(paired.columns) != expected_order:
        raise ValueError("Paired parquet columns do not match the declared 61-feature order")
    if len(paired) != len(official):
        raise ValueError("Paired parquet row count mismatch")
    if not np.isfinite(paired.to_numpy(dtype=np.float64)).all():
        raise ValueError("Paired feature file has missing or non-finite values")

    combined = pd.concat(
        [raw["flash"].add_prefix("flash:"), raw["glm53"].add_prefix("glm53:")],
        axis=1,
    )
    relative_names = [
        "p:dlp_mean",
        "p:dlp_q50",
        "p:dlp_first",
        "p:dlp_second",
        "p:dlp_head32",
        "p:dlp_tail32",
        "p:dent_mean",
        "p:dlrk_mean",
        "p:dz_mean",
        "p:excl_t1_diff",
        "p:excl_t5_diff",
    ]
    simple_names = [
        "p:dlp_mean",
        "p:dent_mean",
        "p:dlrk_mean",
        "p:dz_mean",
        "p:excl_t1_diff",
        "p:excl_t5_diff",
    ]
    families = {
        "flash_24": raw["flash"],
        "glm53_24": raw["glm53"],
        "raw_concat_48": combined,
        "paired_61": paired,
        "relative_11": paired[relative_names],
        "simple_relative_6": paired[simple_names],
    }
    return families


def make_model() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=C,
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
        ),
    )


def evaluate_family(
    name: str,
    x: pd.DataFrame,
    official: pd.DataFrame,
    labels: np.ndarray,
    glm_mask: np.ndarray,
    folds: np.ndarray,
    base: np.ndarray,
) -> dict[str, object]:
    pair_y_all = pd.Index(GLM_LABELS).get_indexer(official.model.to_numpy())
    glm_idx = np.asarray([MODEL_LABELS.index(label) for label in GLM_LABELS])
    pair_oof = np.zeros((len(official), len(GLM_LABELS)), dtype=np.float64)
    out_folds = np.full(len(official), -1, dtype=np.int8)
    x_array = x.to_numpy(dtype=np.float64)

    for fold in np.unique(folds):
        train = (folds != fold) & glm_mask
        valid = folds == fold
        if set(official.prompt_id[train]) & set(official.prompt_id[valid]):
            raise ValueError(f"Prompt leakage for {name}, fold {fold}")
        model = make_model()
        model.fit(x_array[train], pair_y_all[train])
        pair_oof[valid] = model.predict_proba(x_array[valid])
        out_folds[valid] = fold

    if (out_folds < 0).any() or not np.isfinite(pair_oof).all():
        raise ValueError(f"Incomplete/non-finite OOF predictions for {name}")
    y_pair = pair_y_all[glm_mask]
    pair_pred = pair_oof[glm_mask].argmax(axis=1)
    row: dict[str, object] = {
        "feature_set": name,
        "feature_count": int(x.shape[1]),
        "rows": len(official),
        "glm_rows": int(glm_mask.sum()),
        "glm_prompt_groups": int(official.loc[glm_mask, "prompt_id"].nunique()),
        "conditional_ba": float(balanced_accuracy_score(y_pair, pair_pred)),
        "conditional_macro_f1": float(f1_score(y_pair, pair_pred, average="macro")),
    }

    row["conditional_log_loss"] = float(
        -np.log(pair_oof[glm_mask, y_pair].clip(1e-15)).mean()
    )

    fused = update_glm_probability_mass(base, pair_oof, glm_idx, 1.0)
    row.update({f"fused_{k}": v for k, v in metrics(labels, fused).items()})
    low, high = interval(
        labels,
        fused.argmax(axis=1),
        base.argmax(axis=1),
        official.prompt_id.to_numpy(),
        2000,
    )
    row["paired_prompt_ba_delta_low"] = float(low)
    row["paired_prompt_ba_delta_high"] = float(high)
    row["provider_mass_max_abs_delta"] = float(
        np.max(np.abs(fused[:, glm_idx].sum(axis=1) - base[:, glm_idx].sum(axis=1)))
    )
    return row


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    official, labels, original, *_ = data()
    glm_mask = official.model.isin(GLM_LABELS).to_numpy()
    families = load_feature_families(official)
    rows: list[dict[str, object]] = []
    with threadpool_limits(limits=2):
        for env, folds, _ in partitions(official, original):
            base_frame = pd.read_csv(
                PREDICTIONS / f"v5_{env}.csv", dtype={"id": str}
            )
            if not np.array_equal(base_frame.id.to_numpy(), official.id.astype(str)):
                raise ValueError(f"V5 OOF row alignment mismatch for {env}")
            base = base_frame[list(MODEL_LABELS)].to_numpy(dtype=np.float64)
            if not np.isfinite(base).all() or not np.allclose(base.sum(axis=1), 1.0):
                raise ValueError(f"Invalid V5 OOF probabilities for {env}")
            for name, x in families.items():
                result = evaluate_family(
                    name, x, official, labels, glm_mask, folds, base
                )
                rows.append({"environment": env, **result})
                print(env, name, result["conditional_ba"], result["fused_balanced_accuracy"], flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "likelihood_feature_ablation.csv", index=False)
    metadata = {
        "dataset": "lumibee/ntl-prefixb-full-115",
        "sha256_manifest": json.loads(
            Path("reports/v6/training/pb115_likelihood_oof.json").read_text(
                encoding="utf-8"
            )
        )["feature_files_sha256"],
        "folds": "archived original, topic-held-out, grouped seeds 103 and 271",
        "preprocessing": "fold-local StandardScaler and balanced LogisticRegression",
        "classifier_C": C,
        "random_seed": SEED,
        "fusion": "fixed strength 1.0, preserve V5 GLM probability mass",
        "feature_set_order": {name: list(frame.columns) for name, frame in families.items()},
        "locked_evaluation_cohort_used": False,
        "v5_probabilities": "archived grouped OOF; exploratory full fusion, not outer-nested V5 refit",
    }
    (OUTPUT / "likelihood_feature_ablation.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
