"""Evaluate a screened external Claude specialist after the V3 baseline finishes."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from v3_topic_residual import paired_interval

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.evaluation.smoke import read_oof
from llmprint.models.classical.smoke import build
from llmprint.training.v2 import load_data

REPORT = Path("reports/v3_1a")
SETTINGS = Path("configs/kaggle/v31a_claude.json")
MODEL_NAMES = np.asarray(MODEL_LABELS)
CLAUDE_MASK = np.array([MODEL_TO_PROVIDER[name] == "Anthropic" for name in MODEL_NAMES])
CLAUDE = MODEL_NAMES[CLAUDE_MASK]


def fit_specialist(train, pool, settings):
    """Fit only on the supplied official training partition and external pool."""
    x = pd.concat([train, pool], ignore_index=True)
    external_weight = (
        settings["external_to_official_training_weight"]
        * len(train)
        / max(len(pool), 1)
    )
    weights = np.r_[np.ones(len(train)), np.full(len(pool), external_weight)]
    fused = build("fused", settings["seed"], settings["threads"])
    classifier = make_pipeline(
        fused.steps[0][1],
        LogisticRegression(C=settings["regularization"], max_iter=1000),
    )
    classifier.fit(x.text, x.model, logisticregression__sample_weight=weights)
    return classifier


def specialist(train, pool, valid, settings):
    classifier = fit_specialist(train, pool, settings)
    positions = pd.Index(classifier.classes_).get_indexer(CLAUDE)
    return classifier.predict_proba(valid.text)[:, positions]


def blend(base, specialist_probability, mix):
    """Reallocate probability only within the baseline Claude mass."""
    result = base.copy()
    mass = result[:, CLAUDE_MASK].sum(axis=1, keepdims=True)
    result[:, CLAUDE_MASK] = (1 - mix) * result[
        :, CLAUDE_MASK
    ] + mix * specialist_probability * mass
    return result


def select_pool(external, settings):
    """Select complete sampled prompt groups as one training-only source."""
    coverage = external.groupby("ancestry").model.nunique()
    groups = coverage[coverage.eq(len(CLAUDE))].sample(
        n=min(settings["complete_ancestry_cap"], coverage.eq(len(CLAUDE)).sum()),
        random_state=settings["seed"],
    )
    pool = external[external.ancestry.isin(groups.index)]
    if not len(pool):
        raise ValueError("The external screen found no complete Claude groups")
    return pool


def run():
    settings = json.loads(SETTINGS.read_text())
    audit = json.loads((REPORT / "claude_source_audit.json").read_text())
    path = Path("artifacts/v3_1a/claude_screened.parquet")
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit["screened_file_sha256"]:
        raise ValueError("Screened corpus digest mismatch")
    pool = select_pool(pd.read_parquet(path), settings)

    v3 = Path("reports/v3")
    intervals = json.loads((v3 / "topic_residual_intervals.json").read_text())
    v3_metrics = pd.read_csv(v3 / "topic_residual_metrics.csv")
    pooled = v3_metrics[v3_metrics.fold.eq("pooled")].set_index("variant")
    candidates = {
        "d_with_combined": intervals["d_with_combined_minus_d"],
        "d_with_compatibility": intervals["d_with_compatibility_minus_d"],
    }
    eligible = [name for name, ci in candidates.items() if ci[0] > 0]
    baseline = (
        max(eligible, key=lambda name: pooled.at[name, "balanced_accuracy"])
        if eligible
        else "d_control"
    )
    frame, folds = load_data()
    anchors = {
        name: read_oof(Path(f"artifacts/v3/oof_predictions/{name}.csv"), frame, folds)[
            0
        ]
        for name in ("b_control", "b_with_combined", baseline)
    }
    head = {
        name: np.full((len(frame), len(CLAUDE)), np.nan)
        for name in ("official_specialist", "external_specialist")
    }
    with threadpool_limits(limits=settings["threads"]):
        for fold in range(5):
            valid = folds == fold
            train = frame.loc[~valid & frame.model.isin(CLAUDE)]
            if set(train.prompt_id) & set(frame.prompt_id[valid]):
                raise ValueError("Official training and validation prompts overlap")
            evaluation = frame.loc[valid]
            head["official_specialist"][valid] = specialist(
                train, pool.iloc[:0], evaluation, settings
            )
            head["external_specialist"][valid] = specialist(
                train, pool, evaluation, settings
            )
            print(f"Claude specialist fold {fold} complete", flush=True)
    claude_rows = frame.model.isin(CLAUDE)
    rows, effects = [], {}
    oof = path.parent / "oof_predictions"
    oof.mkdir(exist_ok=True)
    for anchor, scores in anchors.items():
        results = {"base": scores} | {
            name: blend(scores, prediction, settings["specialist_mix"])
            for name, prediction in head.items()
        }
        for name, result in results.items():
            np.testing.assert_allclose(result.sum(axis=1), 1.0)
            predicted = MODEL_NAMES[result.argmax(1)]
            cond = CLAUDE[result[:, CLAUDE_MASK].argmax(1)]
            rows.append(
                {
                    "variant": name,
                    "base": anchor,
                    "external_rows": len(pool) if name == "external_specialist" else 0,
                    "balanced_accuracy": balanced_accuracy_score(
                        frame.model, predicted
                    ),
                    "macro_f1": f1_score(frame.model, predicted, average="macro"),
                    "claude_conditional_accuracy": float(
                        np.mean(
                            cond[claude_rows] == frame.model.to_numpy()[claude_rows]
                        )
                    ),
                }
            )
            out = pd.DataFrame(result, columns=MODEL_LABELS)
            out.insert(0, "prediction", predicted)
            out.insert(0, "fold", folds)
            out.insert(0, "id", frame.id)
            out.to_csv(oof / f"{anchor}_{name}.csv", index=False)
        effects[anchor] = {
            "external_minus_official": paired_interval(
                frame, results["official_specialist"], results["external_specialist"]
            ),
            "external_minus_base": paired_interval(
                frame, scores, results["external_specialist"]
            ),
        }
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT / "specialist_metrics.csv", index=False)
    (REPORT / "specialist_intervals.json").write_text(
        json.dumps(effects, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(effects), flush=True)


if __name__ == "__main__":
    while not Path("reports/v3/topic_residual_intervals.json").is_file():
        time.sleep(60)
    run()
