"""Run a prompt-grouped data ablation over the audited V6 Tier A corpus."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_PATH = ROOT / "data/raw/train.csv"
STRICT_PATH = ROOT / "data/external/v6/canonical/strict.parquet"
SOURCE_BALANCED_PATH = ROOT / "data/external/v6/canonical/source_balanced.parquet"
OFFICIAL_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
STRICT_SHA256 = "b1ff51cda598e6487bffdf0a50d0496952d1134c69532021a192d866e9b4612f"
SOURCE_BALANCED_SHA256 = "33098fc90ef671a9d6a44612fb5f349ac6c9b68b6ce01e72c60fa4c21118eb04"
SEED = 42
N_SPLITS = 5
EXTERNAL_CLASS_MASS = 1.0
BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 24301
SOURCES = {
    "kaanefekeles_only": "kaanefekeles/ntl-claude-api-generations",
    "lxdlxdlxd_only": "lxdlxdlxd/ntl-synth-generations-v1",
    "prvsiyan_only": "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=80_000,
                    sublinear_tf=True,
                    lowercase=False,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=40_000,
                    sublinear_tf=True,
                    lowercase=False,
                    dtype=np.float32,
                ),
            ),
        ],
        transformer_weights={"char": 1.0, "word": 0.8},
        n_jobs=1,
    )


def get_conditions(strict: pd.DataFrame, source_balanced: pd.DataFrame) -> dict[str, pd.DataFrame]:
    conditions = {"official_only": strict.iloc[0:0].copy()}
    for condition, source in SOURCES.items():
        conditions[condition] = strict.loc[strict["generation_source"].eq(source)].copy()
    conditions["strict_all_sources"] = strict.copy()
    conditions["source_balanced"] = source_balanced.copy()
    return conditions


def sample_weights(official_y: np.ndarray, external_y: np.ndarray) -> np.ndarray:
    """Give each covered class external mass equal to one official class mass."""
    n_official = pd.Series(official_y).value_counts().to_dict()
    n_external = pd.Series(external_y).value_counts().to_dict()
    weights = np.ones(len(official_y) + len(external_y), dtype=np.float64)
    for offset, label in enumerate(external_y, start=len(official_y)):
        weights[offset] = (
            EXTERNAL_CLASS_MASS
            * n_official.get(label, 0)
            / max(n_external.get(label, 0), 1)
        )
    return weights


def align_probabilities(
    probabilities: np.ndarray,
    model_classes: np.ndarray,
    class_order: list[str],
) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(class_order)), dtype=np.float64)
    class_index = {label: i for i, label in enumerate(class_order)}
    for source_index, label in enumerate(model_classes):
        aligned[:, class_index[str(label)]] = probabilities[:, source_index]
    row_sums = aligned.sum(axis=1, keepdims=True)
    if not np.isfinite(aligned).all() or np.any(row_sums <= 0):
        raise ValueError("Model produced invalid probabilities")
    return aligned / row_sums


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    confidence = p.max(axis=1)
    prediction = p.argmax(axis=1)
    correct = prediction == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in itertools.pairwise(edges):
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def topk_balanced_recall(y_index: np.ndarray, p: np.ndarray, k: int = 3) -> float:
    top = np.argpartition(p, -k, axis=1)[:, -k:]
    per_class = []
    for label in np.unique(y_index):
        mask = y_index == label
        per_class.append(np.isin(top[mask], label).any(axis=1).mean())
    return float(np.mean(per_class))


def metric_row(
    condition: str,
    y_index: np.ndarray,
    probabilities: np.ndarray,
    class_order: list[str],
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(len(class_order), dtype=np.float64)[y_index]
    return {
        "condition": condition,
        "balanced_accuracy": float(recall_score(y_index, predictions, average="macro")),
        "macro_f1": float(f1_score(y_index, predictions, average="macro")),
        "top3_balanced_recall": topk_balanced_recall(y_index, probabilities),
        "log_loss": float(log_loss(y_index, probabilities, labels=np.arange(len(class_order)))),
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "ece_15": expected_calibration_error(y_index, probabilities),
    }


def paired_prompt_bootstrap(
    y_index: np.ndarray,
    groups: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
) -> tuple[float, float, float]:
    unique_groups = np.unique(groups)
    row_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = np.empty(BOOTSTRAPS, dtype=np.float64)
    for replicate in range(BOOTSTRAPS):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([row_indices[group] for group in sampled_groups])
        y = y_index[indices]
        candidate_ba = recall_score(y, candidate[indices].argmax(axis=1), average="macro")
        baseline_ba = recall_score(y, baseline[indices].argmax(axis=1), average="macro")
        differences[replicate] = candidate_ba - baseline_ba
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return float(differences.mean()), float(lower), float(upper)


def evaluate_condition(
    condition: str,
    external: pd.DataFrame,
    official: pd.DataFrame,
    class_order: list[str],
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    text = official["text"].astype(str).to_numpy()
    labels = official["model"].astype(str).to_numpy()
    groups = official["prompt_id"].astype(str).to_numpy()
    label_index = {label: i for i, label in enumerate(class_order)}
    y_index = np.array([label_index[label] for label in labels], dtype=np.int64)
    probabilities = np.zeros((len(official), len(class_order)), dtype=np.float64)
    fold_numbers = np.full(len(official), -1, dtype=np.int8)
    fold_rows = []
    started = time.perf_counter()

    for fold, (train_indices, valid_indices) in enumerate(fold_splits):
        official_train = official.iloc[train_indices]
        external_text = external["text"].astype(str).to_numpy() if len(external) else np.array([], dtype=str)
        external_labels = external["model"].astype(str).to_numpy() if len(external) else np.array([], dtype=str)
        train_texts = np.concatenate([official_train["text"].astype(str).to_numpy(), external_text])
        train_labels = np.concatenate([official_train["model"].astype(str).to_numpy(), external_labels])
        weights = sample_weights(official_train["model"].astype(str).to_numpy(), external_labels)

        vectorizer = build_vectorizer()
        x_train = vectorizer.fit_transform(train_texts)
        x_valid = vectorizer.transform(text[valid_indices])
        classifier = LogisticRegression(
            C=1.0,
            solver="liblinear",
            max_iter=250,
            random_state=SEED,
        )
        classifier.fit(x_train, train_labels, sample_weight=weights)
        aligned = align_probabilities(
            classifier.predict_proba(x_valid), classifier.classes_, class_order
        )
        probabilities[valid_indices] = aligned
        fold_numbers[valid_indices] = fold
        fold_metric = metric_row(condition, y_index[valid_indices], aligned, class_order)
        fold_metric["fold"] = fold
        fold_metric["valid_rows"] = len(valid_indices)
        fold_rows.append(fold_metric)
        print(
            f"{condition}: fold {fold + 1}/{N_SPLITS} "
            f"BA={fold_metric['balanced_accuracy']:.4f} "
            f"rows={len(train_texts)}",
            flush=True,
        )

    if (fold_numbers < 0).any() or not np.isfinite(probabilities).all():
        raise RuntimeError(f"Incomplete OOF output for {condition}")
    aggregate = metric_row(condition, y_index, probabilities, class_order)
    aggregate["n_external"] = len(external)
    aggregate["external_sources"] = ";".join(sorted(external["generation_source"].unique()))
    aggregate["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    aggregate["fold_mean_ba"] = float(np.mean([row["balanced_accuracy"] for row in fold_rows]))
    aggregate["fold_std_ba"] = float(np.std([row["balanced_accuracy"] for row in fold_rows], ddof=1))

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / f"{condition}_oof.npz",
        ids=official["id"].astype(str).to_numpy(dtype=np.str_),
        labels=labels.astype(np.str_),
        prompt_ids=groups.astype(np.str_),
        fold=fold_numbers,
        class_order=np.asarray(class_order),
        probabilities=probabilities.astype(np.float32),
    )
    return aggregate, pd.DataFrame(fold_rows), probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/v10/data_ablation")
    parser.add_argument("--skip-checksum", action="store_true")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=(
            "official_only",
            "kaanefekeles_only",
            "lxdlxdlxd_only",
            "prvsiyan_only",
            "strict_all_sources",
            "source_balanced",
        ),
        help="Subset for bounded runs; defaults to every registered condition.",
    )
    args = parser.parse_args()

    for path in (OFFICIAL_PATH, STRICT_PATH, SOURCE_BALANCED_PATH):
        if not path.exists():
            raise FileNotFoundError(path)
    checksums = {
        "official_train_sha256": sha256_file(OFFICIAL_PATH),
        "strict_parquet_sha256": sha256_file(STRICT_PATH),
        "source_balanced_parquet_sha256": sha256_file(SOURCE_BALANCED_PATH),
    }
    expected = {
        "official_train_sha256": OFFICIAL_SHA256,
        "strict_parquet_sha256": STRICT_SHA256,
        "source_balanced_parquet_sha256": SOURCE_BALANCED_SHA256,
    }
    if not args.skip_checksum and checksums != expected:
        raise ValueError(f"Input checksum mismatch: actual={checksums}; expected={expected}")

    official = pd.read_csv(OFFICIAL_PATH)
    strict = pd.read_parquet(STRICT_PATH)
    source_balanced = pd.read_parquet(SOURCE_BALANCED_PATH)
    class_order = sorted(official["model"].astype(str).unique().tolist())
    if len(official) != 2699 or len(class_order) != 18 or official["prompt_id"].nunique() != 150:
        raise ValueError("Official training corpus dimensions differ from the audited release")
    if not set(strict["model"].astype(str)).issubset(class_order):
        raise ValueError("External corpus includes unsupported class labels")
    if strict["eligibility_status"].ne("admitted").any() or strict["provenance_tier"].ne("A").any():
        raise ValueError("Strict export contains rows outside the Tier A admitted corpus")
    if strict["normalized_text_sha256"].duplicated().any():
        raise ValueError("Strict export contains duplicate normalized text hashes")

    fold_builder = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_splits = list(
        fold_builder.split(
            official["text"], official["model"], groups=official["prompt_id"]
        )
    )
    for fold, (train_indices, valid_indices) in enumerate(fold_splits):
        overlap = set(official.iloc[train_indices]["prompt_id"]) & set(
            official.iloc[valid_indices]["prompt_id"]
        )
        coverage = set(official.iloc[valid_indices]["model"])
        if overlap or coverage != set(class_order):
            raise ValueError(f"Fold {fold} has prompt overlap or incomplete class coverage")

    conditions = get_conditions(strict, source_balanced)
    all_condition_names = list(conditions)
    if args.conditions:
        conditions = {name: conditions[name] for name in args.conditions}
    metric_rows = []
    fold_metric_frames = []
    probabilities_by_condition: dict[str, np.ndarray] = {}
    for condition, external in conditions.items():
        result, fold_metrics, probabilities = evaluate_condition(
            condition, external, official, class_order, fold_splits, args.output
        )
        metric_rows.append(result)
        fold_metric_frames.append(fold_metrics)
        probabilities_by_condition[condition] = probabilities

    official_labels = official["model"].astype(str).to_numpy()
    label_index = {label: i for i, label in enumerate(class_order)}
    y_index = np.array([label_index[label] for label in official_labels], dtype=np.int64)
    groups = official["prompt_id"].astype(str).to_numpy()
    baseline = probabilities_by_condition["official_only"]
    for row in metric_rows:
        row["delta_ba_vs_official"] = row["balanced_accuracy"] - next(
            item["balanced_accuracy"] for item in metric_rows if item["condition"] == "official_only"
        )
        if row["condition"] == "official_only":
            row["paired_bootstrap_delta_mean"] = 0.0
            row["paired_bootstrap_delta_ci_low"] = 0.0
            row["paired_bootstrap_delta_ci_high"] = 0.0
        else:
            mean, low, high = paired_prompt_bootstrap(
                y_index, groups, probabilities_by_condition[row["condition"]], baseline
            )
            row["paired_bootstrap_delta_mean"] = mean
            row["paired_bootstrap_delta_ci_low"] = low
            row["paired_bootstrap_delta_ci_high"] = high

    all_metrics = pd.DataFrame(metric_rows)
    fold_metrics = pd.concat(fold_metric_frames, ignore_index=True)
    per_class_rows = []
    for condition, probabilities in probabilities_by_condition.items():
        predicted = probabilities.argmax(axis=1)
        recalls = recall_score(y_index, predicted, labels=np.arange(len(class_order)), average=None)
        for label, recall in zip(class_order, recalls):
            per_class_rows.append({"condition": condition, "model": label, "recall": float(recall)})

    output_root = ROOT / "reports/v10"
    output_root.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(output_root / "data_ablation_results.csv", index=False)
    fold_metrics.to_csv(output_root / "data_ablation_folds.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_root / "data_ablation_per_class.csv", index=False)
    manifest = {
        "experiment_id": "V10-D01",
        "status": "COMPLETED",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "group_column": "prompt_id",
        "official_rows": len(official),
        "official_prompt_groups": int(official["prompt_id"].nunique()),
        "class_order": class_order,
        "strict_external_rows": len(strict),
        "strict_external_source_counts": strict["generation_source"].value_counts().to_dict(),
        "strict_external_class_counts": strict["model"].value_counts().to_dict(),
        "source_balanced_rows": len(source_balanced),
        "conditions_evaluated": list(conditions),
        "conditions_deferred": [
            name for name in all_condition_names if name not in conditions
        ],
        "input_checksums": checksums,
        "external_class_mass_relative_to_official": EXTERNAL_CLASS_MASS,
        "bootstrap": {"unit": "prompt_id", "replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
        "output_predictions": str(args.output.resolve()),
        "interpretation_limit": "Sparse TF-IDF data ablation; not a V7/V9 neural-stack ablation or independent test.",
    }
    (output_root / "data_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(all_metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
