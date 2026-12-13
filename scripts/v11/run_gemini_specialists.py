"""Run grouped, fold-local Gemini specialist comparisons from verified caches."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from v4_checkpoint1 import interval, metrics
from v6_baseline import CORPUS, data, partitions
from v6_baseline import REPORT as V6_REPORT
from v6_extract import CACHE, digest_text

from llmprint.constants import MODEL_LABELS
from llmprint.v11.specialists import mass_preserving_correction

V11_ART = ROOT / "artifacts" / "v11" / "predictions"
V11_REPORT = ROOT / "reports" / "v11"
SOURCE = "prvsiyan/prvsiyans-extended-name-that-llm-dataset"
FOUR = [
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]
THREE = ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.8-flash"]
PAIR = ["gemini-3.6-flash", "gemini-3.8-flash"]
# Google output-use terms have not been reconciled with the source's generation
# dates and task scope. External-content training is disabled on future runs.
EXTERNAL_TRAINING_RIGHTS_CLEARED = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_inputs(official: pd.DataFrame, external: pd.DataFrame) -> dict:
    summary = json.loads((ROOT / "data/external/v6/manifests/corpus.json").read_text())
    corpus_file = CORPUS / "publisher_attested.parquet"
    if (
        sha256(corpus_file)
        != summary["corpora"]["publisher_attested.parquet"]["sha256"]
    ):
        raise ValueError("Publisher-attested corpus checksum mismatch")
    if (
        sha256(ROOT / "data/raw/train.csv")
        != json.loads((V6_REPORT / "execution_manifest.json").read_text())[
            "official_sha256"
        ]
    ):
        raise ValueError("Official training file checksum differs from V6 manifest")
    markers = {}
    for name, ids, text in (
        ("official", official.id, official.text),
        ("external", external.record_id, external.text),
    ):
        marker = json.loads((CACHE / f"{name}.json").read_text())
        if marker["fingerprint"] != digest_text(ids, text):
            raise ValueError(
                f"Cached {name} embeddings do not align with verified rows"
            )
        markers[name] = marker["fingerprint"]
    google = external.loc[external.model.isin(THREE)].copy()
    permitted = (
        google.dataset_id.eq(SOURCE)
        & google.provenance_tier.eq("A")
        & google.eligibility_status.eq("admitted")
        & google.api_route.eq("google")
    )
    if not permitted.all():
        raise ValueError(
            "Google external rows include records outside audited admission"
        )
    if google.prompt_ancestry_id.isna().any():
        raise ValueError("Google rows have missing prompt ancestry")
    if google.duplicated(["prompt_ancestry_id", "model"]).any():
        raise ValueError("Repeated same-class rows share a prompt ancestry")
    if (google.model == "gemini-3.7-flash").any():
        raise ValueError("External Gemini 3.7 rows are not admitted")
    covered = set(google.model)
    return {
        "official_rows": len(official),
        "official_classes": int(official.model.nunique()),
        "external_admitted_rows": len(google),
        "external_class_counts": google.model.value_counts().sort_index().to_dict(),
        "external_source_counts": google.dataset_id.value_counts().to_dict(),
        "external_unique_ancestries": int(google.prompt_ancestry_id.nunique()),
        "ancestry_panels_with_multiple_models": int(
            (google.groupby("prompt_ancestry_id").model.nunique() > 1).sum()
        ),
        "external_direct_route_only": True,
        "external_3_7_rows": int((google.model == "gemini-3.7-flash").sum()),
        "cache_fingerprints": markers,
        "manifest_sha256": summary["corpora"]["publisher_attested.parquet"]["sha256"],
        "strict_equal_publisher_attested": sha256(CORPUS / "strict.parquet")
        == sha256(corpus_file),
        "external_labels": sorted(covered),
        "prior_lockbox_used": False,
        "provider_training_use_status": "UNRESOLVED_PENDING_GENERATION_TIME_TERMS_OR_WRITTEN_PERMISSION",
        "external_training_arms_enabled_for_future_runs": EXTERNAL_TRAINING_RIGHTS_CLEARED,
    }


def read_matrix(name: str, mode: str = "mean") -> np.ndarray:
    return np.load(CACHE / f"{name}_{mode}.npy", mmap_mode="r")


def view(matrix: np.ndarray, layers: tuple[int, ...]) -> np.ndarray:
    return np.concatenate(
        [matrix[layer - 1].astype(np.float32) for layer in layers], axis=1
    )


def equal_class_source_weights(labels: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """Assign equal total weight to each observed class/source cell."""
    cells = sorted(set(zip(labels.tolist(), domains.tolist(), strict=True)))
    weight = np.zeros(len(labels), dtype=np.float64)
    cell_mass = 1.0 / len(cells)
    for label, domain in cells:
        mask = (labels == label) & (domains == domain)
        weight[mask] = cell_mass / mask.sum()
    return weight * len(weight)


def fit_predict(x_train, y_train, x_valid, weights=None):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.12, max_iter=1000, class_weight=None),
    )
    fit_kwargs = (
        {} if weights is None else {"logisticregression__sample_weight": weights}
    )
    model.fit(x_train, y_train, **fit_kwargs)
    local = model.predict_proba(x_valid)
    classes = model.named_steps["logisticregression"].classes_
    aligned = np.zeros((len(x_valid), int(np.max(y_train)) + 1), dtype=np.float64)
    aligned[:, classes] = local
    return aligned


def bootstrap_delta(y, pred, control, prompts, draws=2000, seed=117):
    unique, group = np.unique(prompts, return_inverse=True)
    class_count = int(max(y.max(), pred.max(), control.max()) + 1)
    group_support = np.zeros((len(unique), class_count), dtype=np.int32)
    group_delta = np.zeros_like(group_support, dtype=np.int32)
    np.add.at(group_support, (group, y), 1)
    np.add.at(group_delta, (group, y), (pred == y).astype(int) - (control == y))
    counts = np.random.default_rng(seed).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=draws
    )
    support = counts @ group_support
    delta = counts @ group_delta
    present = support > 0
    scores = np.divide(
        delta, support, out=np.zeros_like(delta, dtype=float), where=present
    )
    values = (scores * present).sum(1) / present.sum(1).clip(1)
    return np.quantile(values, [0.025, 0.975]).tolist()


def specialist_predictions(
    official, external, folds, x_official, x_external, labels, arm
):
    label_map = pd.Index(labels)
    y_official = label_map.get_indexer(official.model)
    selected_external = external.loc[external.model.isin(labels)].copy()
    y_external = label_map.get_indexer(selected_external.model)
    ext_positions = selected_external.index.to_numpy()
    if (y_external < 0).any() or (y_official[(y_official >= 0)] < 0).any():
        raise ValueError("Label alignment failed")
    p = np.zeros((len(official), len(labels)), dtype=np.float64)
    for fold in np.unique(folds):
        held = folds == fold
        train = (~held) & (y_official >= 0)
        if arm == "official":
            xx, yy = x_official[train], y_official[train]
            weights = None
        elif arm == "external":
            xx, yy = x_external[ext_positions], y_external
            weights = None
        elif arm == "pooled_equal_class_source":
            xx = np.vstack([x_official[train], x_external[ext_positions]])
            yy = np.r_[y_official[train], y_external]
            domains = np.r_[
                np.zeros(train.sum(), dtype=np.int8),
                np.ones(len(y_external), dtype=np.int8),
            ]
            weights = equal_class_source_weights(yy, domains)
        else:
            raise ValueError(arm)
        present = np.unique(yy)
        if not np.array_equal(present, np.arange(len(labels))):
            raise ValueError(f"Training fold {fold} lacks one or more target classes")
        p[held] = fit_predict(xx, yy, x_official[held], weights)
    return p, y_official


def conditional_metrics(y_true, probabilities, labels):
    mask = y_true >= 0
    y = y_true[mask]
    p = probabilities[mask]
    return {
        "conditional_ba": balanced_accuracy_score(y, p.argmax(1)),
        "conditional_macro_f1": f1_score(y, p.argmax(1), average="macro"),
        "conditional_log_loss": log_loss(y, p, labels=np.arange(len(labels))),
        "conditional_rows": int(mask.sum()),
        "conditional_per_class_recall": json.dumps(
            dict(
                zip(
                    labels,
                    recall_score(
                        y, p.argmax(1), labels=np.arange(len(labels)), average=None
                    ).tolist(),
                    strict=True,
                )
            )
        ),
    }


def evaluate_candidate(name, environment, official, y, base, specialist, labels):
    columns = np.array([MODEL_LABELS.index(label) for label in labels])
    y_conditional = pd.Index(labels).get_indexer(official.model)
    output = mass_preserving_correction(base, specialist, columns, strength=0.30)
    full = metrics(y, output)
    pred, control = output.argmax(1), base.argmax(1)
    low, high = interval(y, pred, control, official.prompt_id.to_numpy(), 2000)
    conditional = conditional_metrics(y_conditional, specialist, labels)
    row = {
        "experiment": name,
        "environment": environment,
        "labels": ";".join(labels),
        **conditional,
        **{f"full_{k}": v for k, v in full.items()},
        "delta_full_ba": full["balanced_accuracy"]
        - metrics(y, base)["balanced_accuracy"],
        "paired_prompt_bootstrap_low": low,
        "paired_prompt_bootstrap_high": high,
        "corrected": int(((pred == y) & (control != y)).sum()),
        "introduced": int(((pred != y) & (control == y)).sum()),
        "strength": 0.30,
        "fusion": "arithmetic_mass_preserving",
    }
    if len(labels) == len(FOUR):
        row["gemini_37_probability_max_abs_change"] = float(
            np.max(
                np.abs(
                    output[:, MODEL_LABELS.index("gemini-3.7-flash")]
                    - base[:, MODEL_LABELS.index("gemini-3.7-flash")]
                )
            )
        )
    if len(labels) == len(THREE):
        row["gemini_37_probability_max_abs_change"] = float(
            np.max(
                np.abs(
                    output[:, MODEL_LABELS.index("gemini-3.7-flash")]
                    - base[:, MODEL_LABELS.index("gemini-3.7-flash")]
                )
            )
        )
    return row, output


def main():
    V11_ART.mkdir(parents=True, exist_ok=True)
    V11_REPORT.mkdir(parents=True, exist_ok=True)
    official, y, original_folds, *_ = data()
    external = pd.read_parquet(CORPUS / "publisher_attested.parquet")
    audit = audit_inputs(official, external)
    official_cache = read_matrix("official")
    external_cache = read_matrix("external")
    summaries = []
    for environment, folds, base in partitions(official, original_folds):
        if environment not in {"original", "topic", "103", "271"}:
            continue
        base_frame = pd.read_csv(
            ROOT / "artifacts" / "v6" / "predictions" / f"v5_{environment}.csv",
            dtype={"id": str},
        )
        if not np.array_equal(base_frame.id.to_numpy(), official.id.to_numpy()):
            raise ValueError(f"V5 baseline rows misaligned in {environment}")
        base = base_frame[list(MODEL_LABELS)].to_numpy(dtype=np.float64)
        if not np.allclose(base.sum(1), 1.0, atol=1e-5):
            raise ValueError("V5 baseline probabilities are invalid")
        for rep_name, layers in (
            ("layer6_mean", (6,)),
            ("layer6_12_mean_concat", (6, 12)),
        ):
            xi = view(official_cache, layers)
            xe = view(external_cache, layers)
            for labels, arms, prefix in (
                (FOUR, ["official"], "official_four_way"),
                (
                    THREE,
                    ["official"]
                    + (
                        ["external", "pooled_equal_class_source"]
                        if EXTERNAL_TRAINING_RIGHTS_CLEARED
                        else []
                    ),
                    "covered_three_way",
                ),
                (
                    PAIR,
                    ["official"]
                    + (
                        ["external", "pooled_equal_class_source"]
                        if EXTERNAL_TRAINING_RIGHTS_CLEARED
                        else []
                    ),
                    "flash_pair",
                ),
            ):
                for arm in arms:
                    probabilities, y_cond = specialist_predictions(
                        official, external, folds, xi, xe, labels, arm
                    )
                    cmetrics = conditional_metrics(y_cond, probabilities, labels)
                    summaries.append(
                        {
                            "environment": environment,
                            "representation": rep_name,
                            "specialist": prefix,
                            "arm": arm,
                            "labels": ";".join(labels),
                            **cmetrics,
                        }
                    )
                    # Integrate only the predeclared layer-6 conditional specialist.
                    # This limits multiplicity and leaves concatenation as a representation comparison.
                    if rep_name == "layer6_mean":
                        result, output = evaluate_candidate(
                            f"{prefix}_{arm}_layer6",
                            environment,
                            official,
                            y,
                            base,
                            probabilities,
                            labels,
                        )
                        result["arm"] = arm
                        summaries.append({"record_type": "integration", **result})
                        out_path = V11_ART / f"{environment}_{prefix}_{arm}_layer6.npy"
                        np.save(out_path, output.astype(np.float32))
                        pred_path = (
                            V11_ART
                            / f"{environment}_{prefix}_{arm}_layer6_specialist.npy"
                        )
                        np.save(pred_path, probabilities.astype(np.float32))
        print(f"Completed {environment}", flush=True)
    result_frame = pd.DataFrame(summaries)
    result_frame.to_csv(V11_REPORT / "gemini_specialist_results.csv", index=False)
    (V11_REPORT / "gemini_input_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(result_frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
