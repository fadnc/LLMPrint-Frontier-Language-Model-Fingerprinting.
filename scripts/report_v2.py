"""Render the V2 release report from measured experiment and deployment files."""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.training.v2 import ROOT, load_data

REPORTS = Path("reports/v2")
matplotlib.use("Agg")


def render() -> None:
    """Create comparison, error, and research records for the packaged recipe."""
    resources = json.loads((REPORTS / "resource_usage.json").read_text())
    metrics = pd.read_csv(REPORTS / "model_comparison.csv").set_index("model")
    pilot = json.loads((REPORTS / "transformer_pilot_outer0.json").read_text())
    manifest = json.loads((REPORTS / "data_manifest.json").read_text())
    name = resources["recipe"]["name"]
    selected, baseline = metrics.loc[name], metrics.loc["fused"]
    gain = selected.balanced_accuracy - baseline.balanced_accuracy
    comparison = [
        f"| {rank} | {model} | {row.balanced_accuracy:.2%} | {row.macro_f1:.2%} | "
        f"{row.fold_sd * 100:.2f} | {row.fit_seconds:.1f} | {row.status} |"
        for rank, (model, row) in enumerate(metrics.iterrows(), 1)
    ]
    stat = pd.read_csv(
        REPORTS / "tables" / f"{name}_class_report.csv", index_col=0
    ).iloc[:18]
    lowest = stat.recall.nsmallest(4)
    matrix = pd.read_csv(REPORTS / "tables" / f"{name}_confusion.csv", index_col=0)
    confusion = sorted(
        [
            (int(matrix.loc[a, b]), a, b)
            for a in matrix.index
            for b in matrix.columns
            if a != b
        ],
        reverse=True,
    )[:8]
    length = pd.read_csv(REPORTS / "tables" / f"{name}_by_length.csv")
    low_class = "\n".join(
        f"- {label} recall was {value:.2%}." for label, value in lowest.items()
    )
    hard = "\n".join(f"- {a} → {b} in {count} passages." for count, a, b in confusion)
    lengths = "\n".join(
        f"- {row.band} words, {row.rows} rows, balanced accuracy {row.balanced_accuracy:.2%}."
        for row in length.itertuples()
    )
    (REPORTS / "error_analysis.md").write_text(
        f"# Errors for {name}\n\nProvider accuracy was {selected.provider_accuracy:.2%}. "
        f"Top-2, top-3 and top-5 accuracy were {selected.top2:.2%}, {selected.top3:.2%} and "
        f"{selected.top5:.2%}.\n\n## Lowest class recall\n\n{low_class}\n\n"
        f"## Most frequent directed confusions\n\n{hard}\n\n## Length bands\n\n{lengths}\n",
        encoding="utf-8",
    )
    external = pd.read_csv(REPORTS / "external_data_ablation.csv")
    external_rank = "\n".join(
        f"- {row.model} reached {row.balanced_accuracy:.2%}."
        for row in external.itertuples()
    )
    best = metrics.iloc[0]
    peer = pd.read_csv(
        REPORTS / "neighbor_diagnostics.csv"
    ).weighted_same_prompt_share.mean()
    robustness = pd.read_csv(REPORTS / "robustness_results.csv")
    robustness_text = "\n".join(
        f"- Retaining {row.retained_fraction:.0%} of passages yielded {row.balanced_accuracy:.2%}, "
        f"versus {row.independent_row_baseline:.2%} before correction."
        for row in robustness.itertuples()
    )
    (REPORTS / "ensemble_analysis.md").write_text(
        f"# Ensemble and candidate correction\n\nThe released candidate is `{name}`. "
        f"The strongest measured candidate was `{metrics.index[0]}` at {best.balanced_accuracy:.2%}. "
        f"The average same-prompt share of graph weight was {peer:.2%}. "
        "Aggregation and strengths were compared on the same development folds. "
        "The paired interval quantifies variation across prompts for the selected comparison.\n\n"
        f"{robustness_text}\n",
        encoding="utf-8",
    )
    header = (
        "| Rank | Model | Balanced accuracy | Macro F1 | Fold SD (pp) | Fit seconds | Status |\n"
        "|---:|---|---:|---:|---:|---:|---|\n"
    )
    table = header + "\n".join(comparison)
    components = ", ".join(resources["recipe"]["components"])
    report = f"""# LLMPrint V2 final report

## Result

The released `{name}` achieved **{selected.balanced_accuracy:.2%}** pooled balanced accuracy and **{selected.macro_f1:.2%}** macro F1. V1 reproduced at {baseline.balanced_accuracy:.2%} with exact OOF agreement. The gain was **{gain * 100:+.2f} percentage points** ({gain / baseline.balanced_accuracy:+.1%} relative), with a paired prompt-bootstrap 95% interval of {selected.delta_ci_low * 100:+.2f} to {selected.delta_ci_high * 100:+.2f} points. The historical V1 public Kaggle score of 34.80% was supplied by the user. V2 uses the same development folds and has no external confirmation or public Kaggle score.

## Data and transfer

The audit found {manifest["official"]:,} official passages, {manifest["external_verified"]:,} verified external training candidates, and {manifest["quarantined"]:,} quarantined examples. Alternate CSV, Parquet, and workbook representations were counted once per collection. The selected submission recipe uses official labels only. [External audit](external_data_audit.md) · [Leakage report](leakage_report.md)

{external_rank}

## Neural experiments

Frozen LUSR logistic reached {metrics.loc["lusr"].balanced_accuracy:.2%} and its MLP head reached {metrics.loc["frozen_mlp"].balanced_accuracy:.2%}. The cross-prompt contrastive plus provider multitask head reached {metrics.loc["contrastive"].balanced_accuracy:.2%}. The transformer pilot reduced the debug minibatch loss from {pilot["debug_loss_initial"]:.3f} to {pilot["debug_loss_final"]:.3f}. The selected epoch scored {pilot["outer_ba"]:.2%} on its single outer fold with {pilot["train_rows"]:,} training examples and peak GPU allocation of {pilot["peak_vram_bytes"] / (1024**2):.0f} MiB. The outer pilot result is excluded from the five-fold leaderboard. [Neural pilot](transformer_pilot_outer0.json) · [Checkpoint candidates](../../research/v2/model_candidates.md)

## Architecture

```mermaid
flowchart LR
    T[Passage text] --> A[Character and word TF-IDF plus stylometry]
    T --> M[Multiview lexical style classifier]
    T --> B[Frozen LUSR vectors]
    B --> C[Regularized style classifier]
    B --> D[Prompt-blocked contrastive head]
    A --> E[Geometric probability aggregation]
    M --> E
    C --> E
    D --> E
    T --> G[Text-only topic neighborhood]
    G --> R[Soft candidate correction]
    E --> R
    R --> S[Ordered class predictions]
```

The selected recipe uses {components}. Topic inference saw the entire unlabeled held-out batch and identified text-similar neighbors. Weight in valid same-prompt neighbors averaged {peer:.2%}. Every label remains available after correction. The robustness stress test sampled smaller batches with missing peers. [Ensemble analysis](ensemble_analysis.md) · [Error analysis](error_analysis.md)

## Model leaderboard

All table entries use the original five official folds. Fit times include component training where those durations are recorded. Results from aggregation, context penalties and model selection on these folds are exploratory.

{table}

## Deployment

The training recipe uses a version check before loading Joblib and can refit offline to avoid mismatched scikit-learn deserialization. The CLI produced {resources["example_rows"]} validated interactive predictions. On the local benchmark, {resources["benchmark_rows"]:,} passages took {resources["benchmark_seconds"]:.2f} seconds and the offline ZIP was {resources["archive_bytes"] / (1024**2):.1f} MiB. The Kaggle notebook and artifact still need to run in Kaggle’s scoring environment. [Deployment guide](../../docs/KAGGLE_V2_SUBMISSION_GUIDE.md) · [Resource record](resource_usage.json)

## Unresolved experiments

No assumption of a fixed hidden class balance was used. Recovery of topic neighbors is measured only on official validation prompts, and hidden batches may differ. The public source pool labels cover eight classes after strict version checks. Source-conditioned effects, external representation pretraining, topic-held-out confirmation, full transformer CV, byte CNNs, POS features, and reference-model likelihood remain outside the completed measurements. [Manifest](execution_manifest.json)
"""
    (REPORTS / "final_report.md").write_text(report, encoding="utf-8")
    figures = REPORTS / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    shortlist = metrics.head(14).iloc[::-1]
    ax.barh(shortlist.index, shortlist.balanced_accuracy)
    ax.set_xlabel("Official grouped balanced accuracy")
    fig.tight_layout()
    fig.savefig(figures / "leaderboard.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(length.band, length.balanced_accuracy)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Words in passage")
    ax.set_ylabel("Balanced accuracy")
    fig.tight_layout()
    fig.savefig(figures / "length_bands.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 9))
    fractions = matrix.div(matrix.sum(axis=1), axis=0)
    heat = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(MODEL_LABELS)), MODEL_LABELS, rotation=90)
    ax.set_yticks(range(len(MODEL_LABELS)), MODEL_LABELS)
    ax.set_xlabel("Predicted model")
    ax.set_ylabel("True model")
    fig.colorbar(heat, ax=ax, label="Share within true class")
    fig.tight_layout()
    fig.savefig(figures / "selected_confusion.png", dpi=140)
    plt.close(fig)
    truth, folds = load_data()
    p, prediction = read_oof(ROOT / "oof_predictions" / f"{name}.csv", truth, folds)
    confidence = p.max(axis=1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    calibration_data = pd.DataFrame(
        {"bin": bins, "confidence": confidence, "correct": prediction == truth.model}
    )
    calibration = calibration_data.groupby("bin").agg(
        count=("correct", "size"),
        confidence=("confidence", "mean"),
        accuracy=("correct", "mean"),
    )
    calibration.to_csv(REPORTS / "tables/selected_calibration.csv")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.plot(calibration.confidence, calibration.accuracy, marker="o")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")
    fig.tight_layout()
    fig.savefig(figures / "selected_calibration.png", dpi=140)
    plt.close(fig)
    curve = external[external.model.str.startswith("external_linear_balanced_")].copy()
    if not curve.empty:
        curve["nominal_ratio"] = (
            curve.model.str.rsplit("_", n=1).str[-1].astype(float) / 100
        )
        curve = curve.sort_values("nominal_ratio")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            curve.nominal_ratio,
            curve.balanced_accuracy,
            marker="o",
            label="Class-balanced pool",
        )
        ax.axhline(
            metrics.loc["external_official", "balanced_accuracy"],
            linestyle="--",
            color="gray",
            label="Official-only fit",
        )
        ax.set_xlabel("Nominal external-to-official training ratio")
        ax.set_ylabel("Official grouped balanced accuracy")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "external_scaling.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    render()
