"""Evaluate existing grouped OOF predictions and a fixed reranking ablation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.evaluation.smoke import read_oof
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.inference.deploy_v22 import VARIANTS, geometric
from llmprint.training.v2 import load_data

REPORT = Path("reports/kaggle")
OOF = Path("artifacts/v2/oof_predictions")
CLASSES = np.asarray(MODEL_LABELS)
K = len(CLASSES)
SETTINGS = json.loads(Path("configs/kaggle/generalization.json").read_text())
STRENGTHS = SETTINGS["reranking_strengths"]
PROVIDER_CODES = np.array([PROVIDERS.index(MODEL_TO_PROVIDER[c]) for c in CLASSES])


def confusion_metrics(matrix):
    """Compute macro metrics for a stack of confusion matrices."""
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    actual = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    recall = diagonal / np.maximum(actual, 1)
    f1 = 2 * diagonal / np.maximum(actual + predicted, 1)
    return (
        recall.sum(axis=-1) / np.maximum((actual > 0).sum(axis=-1), 1),
        f1.sum(axis=-1) / np.maximum(((actual + predicted) > 0).sum(axis=-1), 1),
    )


def summary(y, p):
    pred = p.argmax(axis=1)
    matrix = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    ba, f1 = confusion_metrics(matrix)
    confidence = p.max(axis=1)
    correct = pred == y
    bins = np.minimum((confidence * 10).astype(int), 9)
    provider_p = np.column_stack(
        [p[:, PROVIDER_CODES == i].sum(axis=1) for i in range(len(PROVIDERS))]
    )
    provider_y = PROVIDER_CODES[y]
    return {
        "balanced_accuracy": ba,
        "macro_f1": f1,
        "accuracy": correct.mean(),
        "mean_confidence": confidence.mean(),
        "log_loss": -np.log(p[np.arange(len(y)), y].clip(1e-15)).mean(),
        "brier": (np.square(p).sum(axis=1) - 2 * p[np.arange(len(y)), y] + 1).mean(),
        "ece_10": np.abs(
            np.bincount(bins, weights=confidence - correct, minlength=10)
        ).sum()
        / len(y),
        "provider_accuracy": (provider_p.argmax(axis=1) == provider_y).mean(),
    }


def run():
    frame, folds = load_data()
    folds = np.asarray(folds)
    y = pd.Index(CLASSES).get_indexer(frame.model)
    prompts, prompt_indices = np.unique(frame.prompt_id, return_inverse=True)
    assert len(frame) == len(y) and (y >= 0).all()
    assert all(
        frame.loc[folds == f, "prompt_id"]
        .isin(frame.loc[folds != f, "prompt_id"])
        .sum()
        == 0
        for f in range(5)
    )
    source = {"fused": OOF / SETTINGS["fused_oof"]}
    source.update(
        {name: OOF / f"{name}.csv" for name in ("lexical", "lusr", "contrastive")}
    )
    arrays = {name: read_oof(path, frame, folds)[0] for name, path in source.items()}
    predictions = {
        name: geometric([arrays[key] for key in VARIANTS[name]]) for name in "BC"
    }
    predictions["D"] = read_oof(
        OOF / "rerank_extended_geometric_strength3.csv", frame, folds
    )[0]
    # E at strength 3 is the primary comparison, fixed to D's deployed strength.
    for strength in STRENGTHS:
        predictions[f"E_{strength:g}"] = np.empty_like(predictions["B"])
    reconstructed_d = np.empty_like(predictions["D"])
    for fold in range(5):
        valid = folds == fold
        transform = topic_vectorizer().fit(frame.text[~valid])
        graph = neighborhood(transform.transform(frame.text[valid]))
        reconstructed_d[valid] = rerank(
            predictions["C"][valid], graph, SETTINGS["primary_strength"]
        )
        for strength in STRENGTHS:
            predictions[f"E_{strength:g}"][valid] = rerank(
                predictions["B"][valid], graph, strength
            )

    metrics = []
    detail = []
    length = pd.qcut(frame.text.str.len(), 4, labels=False)
    for name, p in predictions.items():
        pred = p.argmax(axis=1)
        matrix = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
        metrics.append({"variant": name, **summary(y, p)})
        for cls, label in enumerate(CLASSES):
            detail.append(
                (
                    "recall",
                    label,
                    name,
                    matrix[cls, cls] / matrix[cls].sum(),
                    matrix[cls].sum(),
                )
            )
            for guess, guessed in enumerate(CLASSES):
                detail.append(
                    (
                        "confusion_count",
                        f"{label} -> {guessed}",
                        name,
                        matrix[cls, guess],
                        matrix[cls].sum(),
                    )
                )
        provider_p = np.column_stack(
            [p[:, PROVIDER_CODES == i].sum(axis=1) for i in range(len(PROVIDERS))]
        )
        for i, provider in enumerate(PROVIDERS):
            subset = PROVIDER_CODES[y] == i
            detail.append(
                (
                    "provider_recall",
                    provider,
                    name,
                    (provider_p[subset].argmax(axis=1) == i).mean(),
                    subset.sum(),
                )
            )
        for dimension, assignments in (
            ("fold", folds),
            ("character_length_quartile", length),
        ):
            for group in np.unique(assignments):
                subset = assignments == group
                for metric, value in summary(y[subset], p[subset]).items():
                    detail.append(
                        (f"{dimension}_{metric}", group, name, value, subset.sum())
                    )
        conf = p.max(axis=1)
        for i in range(10):
            member = np.minimum((conf * 10).astype(int), 9) == i
            if member.any():
                detail.append(
                    (
                        "calibration_accuracy",
                        i,
                        name,
                        (pred[member] == y[member]).mean(),
                        member.sum(),
                    )
                )
                detail.append(
                    (
                        "calibration_confidence",
                        i,
                        name,
                        conf[member].mean(),
                        member.sum(),
                    )
                )

    rng = np.random.default_rng(SETTINGS["bootstrap_seed"])
    # Stratify by held-out fold and resample whole prompts with shared draws.
    prompt_folds = np.zeros(len(prompts), dtype=int)
    prompt_folds[prompt_indices] = folds
    draws = np.zeros((SETTINGS["bootstrap_draws"], len(prompts)), dtype=np.float32)
    for fold in range(5):
        mask = prompt_folds == fold
        draws[:, mask] = rng.multinomial(
            mask.sum(), np.full(mask.sum(), 1 / mask.sum()), size=len(draws)
        )
    bootstraps = {}
    for name, p in predictions.items():
        group_counts = np.zeros((len(prompts), K * K), np.float32)
        np.add.at(group_counts, (prompt_indices, y * K + p.argmax(axis=1)), 1)
        bootstraps[name] = confusion_metrics((draws @ group_counts).reshape(-1, K, K))
    intervals = []
    contrasts = [("B", "C"), ("C", "D"), ("B", "D")]
    contrasts.extend(
        (reference, f"E_{strength:g}")
        for strength in STRENGTHS
        for reference in ("B", "C", "D")
    )
    for reference, candidate in contrasts:
        for metric, ref, cand in zip(
            ("balanced_accuracy", "macro_f1"),
            bootstraps[reference],
            bootstraps[candidate],
            strict=True,
        ):
            lo, hi = np.quantile(cand - ref, [0.025, 0.975])
            measured = {record["variant"]: record[metric] for record in metrics}
            intervals.append(
                {
                    "contrast": f"{candidate} - {reference}",
                    "metric": metric,
                    "delta": measured[candidate] - measured[reference],
                    "lower_95": lo,
                    "upper_95": hi,
                }
            )

    b, c = (predictions[name].argmax(axis=1) for name in "BC")
    cases = np.select(
        [(b == y) & (c != y), (c == y) & (b != y)],
        ["B_only_correct", "C_only_correct"],
        default="other",
    )
    disagreements = pd.DataFrame(
        {
            "id": frame.id,
            "prompt_id": frame.prompt_id,
            "fold": folds,
            "true_model": CLASSES[y],
            "b_prediction": CLASSES[b],
            "c_prediction": CLASSES[c],
            "b_confidence": predictions["B"].max(axis=1),
            "c_confidence": predictions["C"].max(axis=1),
            "characters": frame.text.str.len(),
            "outcome": cases,
        }
    )
    disagreements[b != c].to_csv(REPORT / "b_vs_c_disagreements.csv", index=False)
    pd.DataFrame(
        detail, columns=["analysis", "segment", "variant", "value", "support"]
    ).to_csv(REPORT / "b_vs_c_comparison.csv", index=False)
    pd.DataFrame(metrics).to_csv(REPORT / "variant_e_metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(REPORT / "paired_prompt_bootstrap.csv", index=False)
    for strength in STRENGTHS:
        name = f"E_{strength:g}"
        p = predictions[name]
        out = pd.DataFrame(p, columns=CLASSES)
        out.insert(0, "prediction", CLASSES[p.argmax(axis=1)])
        out.insert(0, "fold", folds)
        out.insert(0, "id", frame.id)
        out.to_csv(OOF / f"deployment_{name}.csv", index=False)
    print(
        f"{len(frame)} rows, {len(prompts)} prompts; {int((b != c).sum())} disagreements"
    )
    print(pd.Series(cases).value_counts().to_string())
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.DataFrame(intervals).to_string(index=False))
    print(
        "Reconstructed D max probability error:",
        abs(reconstructed_d - predictions["D"]).max(),
    )


if __name__ == "__main__":
    run()
