"""Evaluate topic-residual frozen LUSR on the established five grouped folds."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from kaggle_v3_handoff import STATE, ready
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.inference.deploy_v22 import geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data

CONFIG = Path("configs/kaggle/v3_topic_residual.json")
SOURCE = Path("artifacts/v2/oof_predictions")
OUTPUT = Path("artifacts/v3/oof_predictions")
REPORT = Path("reports/v3")


def residual(features, graph, strength):
    """Subtract a text-weighted local centroid, with zero change for isolated rows."""
    return features - strength * (graph @ features)


def weighted_geometric(base, candidate, weight):
    """Blend clipped class probabilities at a fixed, predeclared weight."""
    result = np.exp(
        (1 - weight) * np.log(np.clip(base, 1e-12, 1))
        + weight * np.log(np.clip(candidate, 1e-12, 1))
    )
    return result / result.sum(axis=1, keepdims=True)


def paired_interval(data, control, candidate):
    """Bootstrap the balanced accuracy difference with paired prompt draws."""
    _, prompt = np.unique(data.prompt_id, return_inverse=True)
    truth = pd.Index(MODEL_LABELS).get_indexer(data.model)
    support = np.zeros((prompt.max() + 1, len(MODEL_LABELS)))
    difference = support.copy()
    np.add.at(support, (prompt, truth), 1)
    effect = (candidate.argmax(1) == truth).astype(int) - (control.argmax(1) == truth)
    np.add.at(difference, (prompt, truth), effect)
    size = len(support)
    draws = np.random.default_rng(42).multinomial(
        size, np.full(size, 1 / size), size=2000
    )
    deltas = (draws @ difference / (draws @ support)).mean(axis=1)
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def learned_compatibility(graph, labels, smoothing):
    """Estimate off-diagonal neighbor label associations from training rows."""
    indices = pd.Index(MODEL_LABELS).get_indexer(labels)
    one_hot = np.eye(len(MODEL_LABELS))[indices]
    counts = one_hot.T @ (graph @ one_hot)
    prior = one_hot.mean(axis=0)
    conditional = (counts + smoothing * prior) / (
        counts.sum(axis=1, keepdims=True) + smoothing
    )
    log_lift = np.log(conditional / prior).clip(-0.5, 0.5)
    np.fill_diagonal(log_lift, 0.0)
    return log_lift


def rerank_with_compatibility(probs, graph, log_lift, strength, weight):
    """Retain D's repeat-label penalty and add a bounded learned correction."""
    original = np.log(np.clip(probs, 1e-9, 1))
    p = probs
    for _ in range(4):
        prevalence = graph @ p
        adjusted = original - strength * np.log1p(16 * prevalence)
        corrected = softmax(adjusted + weight * (prevalence @ log_lift.T), axis=1)
        p = 0.35 * p + 0.65 * corrected
    return p


def run():
    settings = json.loads(CONFIG.read_text())
    data, folds = load_data()
    labels = np.asarray(MODEL_LABELS)
    with np.load(settings["embedding_file"]) as cache:
        if not np.array_equal(cache["ids"], data.id):
            raise ValueError("Embedding IDs differ from the official rows")
        vectors = cache["vectors"]
    arrays = [
        read_oof(SOURCE / name, data, folds)[0]
        for name in (
            settings["fused_oof"],
            "lexical.csv",
            "lusr.csv",
            "contrastive.csv",
        )
    ]
    base = geometric(arrays)
    b_control = geometric(arrays[:3])
    reference = read_oof(
        SOURCE / "rerank_extended_geometric_strength3.csv", data, folds
    )[0]
    probabilities = {
        name: np.full_like(base, np.nan)
        for name in (
            "raw_head",
            "residual_head",
            "combined_head",
            "b_control",
            "b_with_combined",
            "d_control",
            "d_with_combined",
            "d_with_compatibility",
        )
    }
    probabilities["b_control"] = b_control
    with threadpool_limits(limits=settings["threads"]):
        for fold in range(5):
            train, valid = folds != fold, folds == fold
            if set(data.prompt_id[train]) & set(data.prompt_id[valid]):
                raise ValueError("Prompt overlap detected")
            topic = topic_vectorizer().fit(data.text[train])
            train_graph = neighborhood(topic.transform(data.text[train]))
            valid_graph = neighborhood(topic.transform(data.text[valid]))
            raw_train, raw_valid = vectors[train], vectors[valid]
            res_train = residual(raw_train, train_graph, settings["residual_strength"])
            res_valid = residual(raw_valid, valid_graph, settings["residual_strength"])
            for name, x_train, x_valid in (
                ("raw_head", raw_train, raw_valid),
                ("residual_head", res_train, res_valid),
                (
                    "combined_head",
                    np.column_stack((raw_train, res_train)),
                    np.column_stack((raw_valid, res_valid)),
                ),
            ):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=settings["ridge_c"], max_iter=1500),
                )
                model.fit(x_train, data.model[train])
                probabilities[name][valid] = aligned_probabilities(model, x_valid)
            mix = settings["new_head_weight"]
            head = probabilities["combined_head"][valid]
            combo = weighted_geometric(base[valid], head, mix)
            probabilities["b_with_combined"][valid] = weighted_geometric(
                b_control[valid], head, mix
            )
            probabilities["d_control"][valid] = rerank(
                base[valid], valid_graph, settings["rerank_strength"]
            )
            probabilities["d_with_combined"][valid] = rerank(
                combo, valid_graph, settings["rerank_strength"]
            )
            compatibility = learned_compatibility(
                train_graph, data.model[train], settings["compatibility_smoothing"]
            )
            probabilities["d_with_compatibility"][valid] = rerank_with_compatibility(
                base[valid],
                valid_graph,
                compatibility,
                settings["rerank_strength"],
                settings["compatibility_strength"],
            )
            print(f"Fold {fold} complete", flush=True)
    np.testing.assert_allclose(probabilities["d_control"], reference, atol=1e-12)
    rows = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    for name, probs in probabilities.items():
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1):
            raise ValueError(f"Invalid OOF probabilities for {name}")
        pred = labels[probs.argmax(axis=1)]
        frame = pd.DataFrame(probs, columns=labels)
        frame.insert(0, "prediction", pred)
        frame.insert(0, "fold", folds)
        frame.insert(0, "id", data.id)
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
        for fold in ("pooled", *range(5)):
            mask = (
                np.ones(len(folds), dtype=bool) if fold == "pooled" else folds == fold
            )
            rows.append(
                {
                    "variant": name,
                    "fold": fold,
                    "rows": int(mask.sum()),
                    "balanced_accuracy": balanced_accuracy_score(
                        data.model[mask], pred[mask]
                    ),
                    "macro_f1": f1_score(data.model[mask], pred[mask], average="macro"),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "topic_residual_metrics.csv", index=False)
    intervals = {
        "b_with_combined_minus_b": paired_interval(
            data, probabilities["b_control"], probabilities["b_with_combined"]
        ),
        "d_with_compatibility_minus_d": paired_interval(
            data, probabilities["d_control"], probabilities["d_with_compatibility"]
        ),
        "combined_minus_raw": paired_interval(
            data, probabilities["raw_head"], probabilities["combined_head"]
        ),
        "d_with_combined_minus_d": paired_interval(
            data, probabilities["d_control"], probabilities["d_with_combined"]
        ),
    }
    (REPORT / "topic_residual_intervals.json").write_text(
        json.dumps(intervals, indent=2) + "\n", encoding="utf-8"
    )
    print(result[result.fold == "pooled"].to_string(index=False), flush=True)
    print(json.dumps(intervals), flush=True)


if __name__ == "__main__":
    while (
        not ready(json.loads(STATE.read_text()))
        or not (REPORT / "kickoff.md").is_file()
    ):
        time.sleep(60)
    run()
