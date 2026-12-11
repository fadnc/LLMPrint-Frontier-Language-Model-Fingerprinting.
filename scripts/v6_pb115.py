"""Evaluate PB115 likelihood features with fold-local classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from v4_checkpoint1 import interval, metrics
from v6_baseline import REPORT, data, digest, partitions

from llmprint.constants import MODEL_LABELS
from llmprint.v6.likelihood import update_glm_probability_mass

DATA = Path("data/external/v6/raw/kaggle/ntl-prefixb-full-115")
OUTPUT = Path("artifacts/v6/predictions")
GLM = ("glm-5.3", "glm-5.3-flash")
BLENDS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    official, labels, original, *_ = data()
    for filename in ("flash_features.csv", "glm53_features.csv"):
        raw_features = pd.read_csv(DATA / filename, usecols=["id"])
        if not np.array_equal(
            raw_features.id.astype(str).to_numpy(), official.id.astype(str).to_numpy()
        ):
            raise ValueError(f"PB115 IDs/order do not match official train: {filename}")
    glm_idx = np.asarray([MODEL_LABELS.index(label) for label in GLM])
    glm_labels = np.isin(official.model.to_numpy(), GLM)

    paired = pd.read_parquet(DATA / "paired_token_features.parquet")
    if len(paired) != len(official):
        raise ValueError("Paired PB115 feature row count mismatch")
    paired_x = paired.to_numpy(dtype=np.float64)
    if not np.isfinite(paired_x).all():
        raise ValueError("Non-finite paired PB115 features")
    if "id" in paired:
        raise ValueError("Unexpected ID column in paired feature matrix")

    records: list[dict[str, float | str | int]] = []
    class_records: list[dict[str, float | str | int]] = []
    error_records: list[dict[str, float | str | int]] = []
    for name, folds, _ in partitions(official, original):
        base_frame = pd.read_csv(OUTPUT / f"v5_{name}.csv", dtype={"id": str})
        if not np.array_equal(base_frame.id.to_numpy(), official.id.astype(str)):
            raise ValueError(f"V5 OOF IDs/order mismatch in {name}")
        base_oof = base_frame[list(MODEL_LABELS)].to_numpy(dtype=np.float64)
        all_oof = np.zeros((len(official), len(MODEL_LABELS)), dtype=np.float64)
        pair_oof = np.zeros((len(official), len(GLM)), dtype=np.float64)
        folds_out = np.full(len(official), -1, dtype=np.int8)
        for fold in np.unique(folds):
            train = folds != fold
            held = folds == fold
            all_model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.1, max_iter=2000, class_weight="balanced", random_state=571
                ),
            )
            all_model.fit(paired_x[train], labels[train])
            all_oof[held] = all_model.predict_proba(paired_x[held])

            binary_train = train & glm_labels
            binary_model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.1, max_iter=2000, class_weight="balanced", random_state=571
                ),
            )
            pair_y = pd.Index(GLM).get_indexer(official.model)
            binary_model.fit(paired_x[binary_train], pair_y[binary_train])
            pair_oof[held] = binary_model.predict_proba(paired_x[held])
            folds_out[held] = fold

        if (folds_out < 0).any():
            raise RuntimeError(f"Incomplete grouped OOF predictions for {name}")
        group_truth = pair_labels(official, glm_labels)
        pair_pred = pair_oof[glm_labels].argmax(1)
        pair_result = {
            "environment": name,
            "experiment": "paired_61_glm_conditional",
            "rows": int(glm_labels.sum()),
            "features": paired_x.shape[1],
            "balanced_accuracy": float(balanced_accuracy_score(group_truth, pair_pred)),
            "macro_f1": float(f1_score(group_truth, pair_pred, average="macro")),
        }
        records.append(pair_result)

        all_metrics = metrics(labels, all_oof)
        all_metrics.update(
            environment=name,
            experiment="paired_61_all18",
            rows=len(labels),
            features=paired_x.shape[1],
        )
        records.append(all_metrics)

        for mix in BLENDS:
            glm_mass = base_oof[:, glm_idx].sum(axis=1)
            fused = update_glm_probability_mass(base_oof, pair_oof, glm_idx, mix)
            np.testing.assert_allclose(fused.sum(axis=1), 1.0, atol=1e-10)
            result = metrics(labels, fused)
            low, high = interval(
                labels,
                fused.argmax(1),
                base_oof.argmax(1),
                official.prompt_id.to_numpy(),
                1000,
            )
            records.append(
                {
                    "environment": name,
                    "experiment": f"v5_plus_pair_mass_mix_{mix:.2f}",
                    **result,
                    "mix": mix,
                    "glm_probability_mass_max_abs_delta": float(
                        np.max(np.abs(fused[:, glm_idx].sum(1) - glm_mass))
                    ),
                    "paired_prompt_bootstrap_delta_ci_low": low,
                    "paired_prompt_bootstrap_delta_ci_high": high,
                }
            )
            if mix == 1.0:
                old_prediction = base_oof.argmax(1)
                new_prediction = fused.argmax(1)
                for class_index, label in enumerate(MODEL_LABELS):
                    selected = labels == class_index
                    class_records.append(
                        {
                            "environment": name,
                            "model": label,
                            "support": int(selected.sum()),
                            "v5_recall": float(
                                np.mean(old_prediction[selected] == class_index)
                            ),
                            "likelihood_recall": float(
                                np.mean(new_prediction[selected] == class_index)
                            ),
                        }
                    )
                error_records.append(
                    {
                        "environment": name,
                        "corrected_errors": int(
                            (
                                (old_prediction != labels) & (new_prediction == labels)
                            ).sum()
                        ),
                        "introduced_errors": int(
                            (
                                (old_prediction == labels) & (new_prediction != labels)
                            ).sum()
                        ),
                        "prediction_changes": int(
                            (old_prediction != new_prediction).sum()
                        ),
                    }
                )

        if name == "original":
            pd.DataFrame(pair_oof, columns=[f"p_{c}" for c in GLM]).assign(
                id=official.id.to_numpy(), fold=folds_out
            ).to_csv(OUTPUT / "pb115_glm_specialist_oof.csv", index=False)
            pd.DataFrame(all_oof, columns=MODEL_LABELS).assign(
                id=official.id.to_numpy(), fold=folds_out
            ).to_csv(OUTPUT / "pb115_all18_oof.csv", index=False)

    frame = pd.DataFrame(records)
    frame.to_csv(REPORT / "pb115_likelihood_oof.csv", index=False)
    pd.DataFrame(class_records).to_csv(REPORT / "pb115_class_recall.csv", index=False)
    pd.DataFrame(error_records).to_csv(
        REPORT / "pb115_error_transitions.csv", index=False
    )
    metadata = {
        "dataset": "lumibee/ntl-prefixb-full-115",
        "dataset_license": "CC0-1.0 per Kaggle metadata",
        "feature_files_sha256": {
            name: digest(DATA / name)
            for name in (
                "flash_features.csv",
                "glm53_features.csv",
                "paired_token_features.parquet",
                "spec.json",
            )
        },
        "rows": len(official),
        "paired_features": int(paired_x.shape[1]),
        "id_alignment": "exact row-by-row alignment verified",
        "folds": "archived original, topic-held-out, seed 103 and seed 271 grouped partitions",
        "preprocessing": "StandardScaler fit on each training fold only",
        "classifier": "balanced LogisticRegression C=0.1",
        "labels_used": "official training labels only",
        "lockbox_used": False,
        "base_probabilities": "V5 aligned OOF probabilities",
        "blend_grid": list(BLENDS),
    }
    (REPORT / "pb115_likelihood_oof.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(frame.to_string(index=False), flush=True)


def pair_labels(official: pd.DataFrame, mask: np.ndarray) -> np.ndarray:
    return pd.Index(GLM).get_indexer(official.model.to_numpy()[mask])


if __name__ == "__main__":
    main()
