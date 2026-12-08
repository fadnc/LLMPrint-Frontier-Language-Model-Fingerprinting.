"""Evaluate checked OOF predictions, model blends, and grouped errors."""

import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.data.official import grouped_folds, read_passages

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = np.asarray(MODEL_LABELS)


def bootstrap(labels, predictions, groups, seed=42) -> tuple[float, float]:
    """Bootstrap prompts and recompute class-balanced recall for each resample."""
    _, indices = np.unique(groups, return_inverse=True)
    codes = pd.Categorical(labels, categories=MODEL_LABELS).codes
    support = np.zeros((indices.max() + 1, len(LABELS)))
    success = support.copy()
    np.add.at(support, (indices, codes), 1)
    np.add.at(success, (indices, codes), labels == predictions)
    rng = np.random.default_rng(seed)
    draw = rng.multinomial(
        len(support), np.full(len(support), 1 / len(support)), size=1000
    )
    estimates = ((draw @ success) / (draw @ support)).mean(axis=1)
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def read_oof(
    path: Path, truth: pd.DataFrame, folds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Require one normalized probability row per official row and the expected split."""
    oof = pd.read_csv(path, dtype={"id": str})
    if (
        list(oof) != ["id", "fold", "prediction", *MODEL_LABELS]
        or oof.id.duplicated().any()
        or set(oof.id) != set(truth.id)
    ):
        raise ValueError(f"Invalid OOF coverage or class order in {path}")
    oof = oof.set_index("id").loc[truth.id]
    if (
        not np.array_equal(oof.fold, folds)
        or not oof.prediction.isin(MODEL_LABELS).all()
    ):
        raise ValueError(f"Invalid folds or predicted labels in {path}")
    probs = oof.loc[:, list(MODEL_LABELS)].to_numpy()
    if (
        not np.isfinite(probs).all()
        or (probs < 0).any()
        or not np.allclose(probs.sum(axis=1), 1)
    ):
        raise ValueError(f"Invalid OOF probabilities in {path}")
    return probs, oof.prediction.to_numpy()


def weighted_blend(
    arrays: list[np.ndarray], labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit simplex weights on pooled OOF log loss for exploratory comparison."""
    components = np.stack(arrays)
    indices = pd.Categorical(labels, categories=MODEL_LABELS).codes
    observed = components[:, np.arange(len(labels)), indices]
    counts = np.bincount(indices)
    row_weight = 1 / counts[indices]
    row_weight /= row_weight.sum()

    def objective(weights):
        return -(row_weight * np.log(np.clip(weights @ observed, 1e-12, 1))).sum()

    initial = np.full(len(arrays), 1 / len(arrays))
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * len(arrays),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.average(components, axis=0, weights=result.x), result.x


def evaluate(data_dir=Path("data/raw"), reports=Path("reports")) -> pd.DataFrame:
    """Write measured comparisons and detailed diagnostics for retained OOF results."""
    truth = read_passages(data_dir / "train.csv", training=True)
    labels, groups = truth.model.to_numpy(), truth.prompt_id.to_numpy()
    folds = grouped_folds(truth)
    registry = pd.read_csv("experiments/registry.csv")
    complete = registry[registry.status.eq("completed")].drop_duplicates(
        "model_name", keep="last"
    )
    tables = reports / "tables"
    figures = reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    arrays, rows = {}, []

    def score(name, probs, predictions, metadata, status="completed"):
        fold_scores = [
            balanced_accuracy_score(labels[folds == i], predictions[folds == i])
            for i in range(5)
        ]
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
        correct = labels == predictions
        confidence = probs.max(axis=1)
        bins = np.minimum((confidence * 10).astype(int), 9)
        ece = sum(
            abs(correct[bins == b].mean() - confidence[bins == b].mean())
            * (bins == b).mean()
            for b in np.unique(bins)
        )
        low, high = bootstrap(labels, predictions, groups)
        provider_true = truth.model.map(MODEL_TO_PROVIDER)
        provider_pred = pd.Series(predictions).map(MODEL_TO_PROVIDER)
        label_indices = pd.Categorical(labels, categories=MODEL_LABELS).codes
        top3 = (
            (np.argsort(probs, axis=1)[:, -3:] == label_indices[:, None])
            .any(axis=1)
            .mean()
        )
        rows.append(
            {
                "model": name,
                "balanced_accuracy": balanced_accuracy_score(labels, predictions),
                "fold_mean": np.mean(fold_scores),
                "fold_std": np.std(fold_scores),
                "accuracy": accuracy_score(labels, predictions),
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
                "weighted_f1": precision_recall_fscore_support(
                    labels, predictions, average="weighted", zero_division=0
                )[2],
                "provider_accuracy": accuracy_score(provider_true, provider_pred),
                "top3_accuracy": top3 if name != "uniform" else 3 / len(LABELS),
                "log_loss": log_loss(
                    labels, probs[:, LABELS.argsort()], labels=sorted(LABELS)
                ),
                "ece": ece,
                "prompt_bootstrap_low": low,
                "prompt_bootstrap_high": high,
                "training_seconds": sum(metadata.get("fit_seconds", [])),
                "inference_seconds": sum(metadata.get("inference_seconds", [])),
                "artifact_bytes": sum(metadata.get("artifact_sizes", [])),
                "status": status,
            }
        )
        arrays[name] = (probs, predictions)
        report = classification_report(
            labels, predictions, labels=LABELS, output_dict=True, zero_division=0
        )
        pd.DataFrame(report).T.to_csv(tables / f"{name}_classification.csv")
        for suffix, kwargs in (("counts", {}), ("normalized", {"normalize": "true"})):
            matrix = confusion_matrix(labels, predictions, labels=LABELS, **kwargs)
            pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
                tables / f"{name}_confusion_{suffix}.csv"
            )
        provider_matrix = confusion_matrix(
            provider_true, provider_pred, labels=PROVIDERS
        )
        pd.DataFrame(provider_matrix, index=PROVIDERS, columns=PROVIDERS).to_csv(
            tables / f"{name}_provider_confusion.csv"
        )
        pd.DataFrame({"fold": range(5), "balanced_accuracy": fold_scores}).to_csv(
            tables / f"{name}_fold_metrics.csv", index=False
        )

    for row in complete.itertuples():
        path = Path(row.artifact_path.replace("\\", "/"))
        probs, predictions = read_oof(path, truth, folds)
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        score(row.model_name, probs, predictions, metadata)
    components = [
        name for name in ("character", "word", "style", "catboost") if name in arrays
    ]
    if len(components) > 1:
        candidates = [arrays[name][0] for name in components]
        equal = np.mean(candidates, axis=0)
        score(
            "ensemble_equal", equal, LABELS[equal.argmax(axis=1)], {}, "exploratory_oof"
        )
        ranks = np.mean(
            [rankdata(candidate, axis=1) for candidate in candidates], axis=0
        )
        ranks /= ranks.sum(axis=1, keepdims=True)
        score(
            "ensemble_rank", ranks, LABELS[ranks.argmax(axis=1)], {}, "exploratory_oof"
        )
        blend, weights = weighted_blend(candidates, labels)
        score(
            "ensemble_weighted",
            blend,
            LABELS[blend.argmax(axis=1)],
            {},
            "weights_fit_on_oof",
        )
        pd.Series(weights, index=components, name="weight").to_csv(
            tables / "ensemble_weights.csv"
        )
    if {"character", "word", "svm"}.issubset(arrays):
        lexical = np.mean(
            [arrays[name][0] for name in ("character", "word", "svm")], axis=0
        )
        score(
            "ensemble_lexical",
            lexical,
            LABELS[lexical.argmax(axis=1)],
            {},
            "exploratory_oof",
        )

    comparison = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    comparison.to_csv(reports / "smoke_model_comparison.csv", index=False)
    comparison.to_csv(reports / "smoke_metrics.csv", index=False)
    ablations = [
        "length",
        "style",
        "style_no_length",
        "style_no_format",
        "style_no_punctuation",
        "function",
        "character",
        "word",
        "punctuation",
        "structure",
        "fused",
        "hierarchy",
    ]
    comparison[comparison.model.isin(ablations)].to_csv(
        reports / "smoke_ablation_results.csv", index=False
    )

    best = comparison[comparison.status.eq("completed")].iloc[0]
    probs, predictions = arrays[best.model]
    confidence = probs.max(axis=1)
    correct = labels == predictions
    words = truth.text.str.split().str.len()
    provider = truth.model.map(MODEL_TO_PROVIDER)
    predicted_provider = pd.Series(predictions).map(MODEL_TO_PROVIDER)
    errors = pd.DataFrame(
        {
            "id": truth.id,
            "prompt_id": truth.prompt_id,
            "truth": labels,
            "prediction": predictions,
            "words": words,
            "correct": correct,
            "confidence": confidence,
            "within_provider": provider.eq(predicted_provider),
        }
    )
    errors["length_band"] = pd.cut(words, bins=[0, 75, 125, 175, np.inf])
    errors["confidence_band"] = pd.cut(
        confidence, bins=np.linspace(0, 1, 11), include_lowest=True
    )
    for group in ("length_band", "confidence_band", "prompt_id"):
        errors.groupby(group, observed=True).agg(
            rows=("correct", "size"),
            accuracy=("correct", "mean"),
            confidence=("confidence", "mean"),
        ).to_csv(tables / f"best_by_{group}.csv")
    errors.loc[~correct].nlargest(30, "confidence").drop(
        columns=["length_band", "confidence_band"]
    ).join(truth.text).to_csv(
        Path("artifacts/metrics") / "misclassified_examples.csv", index=False
    )
    pairs = Counter(zip(labels[~correct], predictions[~correct])).most_common(10)
    (reports / "smoke_error_analysis.md").write_text(
        f"# Grouped errors for {best.model}\n\n"
        f"Exact accuracy was {correct.mean():.2%}. Provider accuracy was "
        f"{provider.eq(predicted_provider).mean():.2%}. "
        f"{errors.loc[~correct, 'within_provider'].mean():.2%} of exact-model errors stayed "
        "within the true provider.\n\n"
        + "\n".join(
            f"- {true} → {pred} in {count} passages" for (true, pred), count in pairs
        )
        + "\n\nLength-band and confidence diagnostics are in tables/. "
        "High-confidence examples stay in the ignored artifacts directory.\n",
        encoding="utf-8",
    )
    plt.figure(figsize=(9, max(5, len(comparison) * 0.3)))
    plt.barh(comparison.model[::-1], comparison.balanced_accuracy[::-1])
    plt.xlabel("Pooled grouped balanced accuracy")
    plt.tight_layout()
    plt.savefig(figures / "smoke_model_comparison.png", dpi=135)
    plt.close()
    calibration = errors.groupby("confidence_band", observed=True).agg(
        accuracy=("correct", "mean"),
        confidence=("confidence", "mean"),
    )
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.plot(calibration.confidence, calibration.accuracy, marker="o")
    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.tight_layout()
    plt.savefig(figures / "smoke_calibration.png", dpi=135)
    plt.close()
    matrix = confusion_matrix(labels, predictions, labels=LABELS, normalize="true")
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=90)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted model")
    ax.set_ylabel("True model")
    fig.colorbar(image, ax=ax, label="Share within true class")
    fig.tight_layout()
    fig.savefig(figures / "smoke_confusion.png", dpi=135)
    plt.close(fig)
    return comparison
