"""Evaluate fold-local specialists and cross-fitted confusion-driven pair corrections."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics
from v5_baseline import ARTIFACT, OUTPUT

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.data.official import grouped_folds
from llmprint.evaluation.smoke import read_oof
from llmprint.training.v2 import load_data


def head(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))


def ranking_features(probabilities, top):
    rows = np.arange(len(top))
    lower, upper = top.T
    preference = np.log(probabilities[rows, lower].clip(1e-9)) - np.log(
        probabilities[rows, upper].clip(1e-9)
    )
    basis = np.eye(probabilities.shape[1])
    return np.column_stack(
        (
            preference,
            probabilities[rows, lower] + probabilities[rows, upper],
            basis[lower],
            basis[upper],
        )
    )


def run(topic: bool = False) -> None:
    settings = yaml.safe_load(Path("configs/v5/specialists.yaml").read_text())
    c = settings["regularization_c"]
    mix = settings["blend"]
    frame, folds = load_data()
    suffix = "_topic" if topic else ""
    baseline = ARTIFACT / "champion_v4_oof.csv"
    if topic:
        assignments = (
            pd.read_csv(OUTPUT / "topic_partition_571.csv").set_index("prompt_id").topic
        )
        folds = frame.prompt_id.map(assignments).to_numpy()
        baseline = ARTIFACT / "V4_topic_571.csv"
    labels = np.asarray(MODEL_LABELS)
    y = pd.Index(labels).get_indexer(frame.model)
    providers = np.asarray([MODEL_TO_PROVIDER[label] for label in labels])
    v4, _ = read_oof(baseline, frame, folds)
    vectors = []
    for path in (
        "artifacts/v2/embeddings/official_lusr.npz",
        "artifacts/v4/embeddings/luar.npz",
    ):
        with np.load(Path(path)) as source:
            np.testing.assert_array_equal(frame.id, source["ids"])
            vectors.append(source["vectors"])
    x = np.hstack(vectors)
    specialist, pairwise, ranker = v4.copy(), v4.copy(), v4.copy()
    specialists, pairs = [], []
    with threadpool_limits(limits=2):
        for fold in np.unique(folds):
            held = np.flatnonzero(folds == fold)
            train = np.flatnonzero(folds != fold)
            inner = grouped_folds(
                frame.iloc[train].reset_index(drop=True), settings["inner_fold_seed"]
            )
            crossfit = np.empty((len(train), len(labels)))
            for f in np.unique(inner):
                fit, val = inner != f, inner == f
                crossfit[val] = (
                    head(c)
                    .fit(x[train[fit]], y[train[fit]])
                    .predict_proba(x[train[val]])
                )
            errors = Counter(
                tuple(sorted((a, b)))
                for a, b in zip(y[train], crossfit.argmax(1), strict=True)
                if a != b
            )
            inner_top = np.sort(
                np.argsort(-crossfit, axis=1, kind="stable")[:, :2], axis=1
            )
            suitable = (inner_top == y[train, None]).any(1)
            r = LogisticRegression(C=0.25).fit(
                ranking_features(crossfit[suitable], inner_top[suitable]),
                (y[train][suitable] == inner_top[suitable, 1]).astype(int),
            )
            outer_proxy = head(c).fit(x[train], y[train]).predict_proba(x[held])
            proxy_top = np.sort(
                np.argsort(-outer_proxy, axis=1, kind="stable")[:, :2], axis=1
            )
            v4_top = np.sort(
                np.argsort(-v4[held], axis=1, kind="stable")[:, :2], axis=1
            )
            shared = np.all(proxy_top == v4_top, axis=1)
            if shared.any():
                shared_rows = held[shared, None]
                shared_classes = v4_top[shared]
                base_pair = v4[shared_rows, shared_classes]
                correction = r.predict_proba(
                    ranking_features(outer_proxy[shared], shared_classes)
                )
                ranker[shared_rows, shared_classes] = (
                    1 - mix
                ) * base_pair + mix * correction * base_pair.sum(1, keepdims=True)
            for provider in np.unique(providers):
                classes = np.flatnonzero(providers == provider)
                if len(classes) < 2:
                    continue
                valid_family = np.isin(y[held], classes)
                fit = train[np.isin(y[train], classes)]
                estimator = head(c).fit(x[fit], y[fit])
                probability = estimator.predict_proba(x[held])
                base = v4[np.ix_(held, classes)]
                specialist[np.ix_(held, classes)] = (
                    1 - mix
                ) * base + mix * probability * base.sum(1, keepdims=True)
                specialists.append(
                    {
                        "fold": fold,
                        "provider": provider,
                        "rows": valid_family.sum(),
                        "conditional_accuracy": (
                            classes[probability.argmax(1)][valid_family]
                            == y[held][valid_family]
                        ).mean(),
                        "conditional_v4_accuracy": (
                            classes[base.argmax(1)][valid_family]
                            == y[held][valid_family]
                        ).mean(),
                    }
                )
            top = np.sort(np.argsort(-v4[held], axis=1, kind="stable")[:, :2], axis=1)
            for (a, b), count in errors.most_common(settings["top_pairs"]):
                classes = np.array([a, b])
                chosen = held[np.all(top == classes, axis=1)]
                fit = train[np.isin(y[train], classes)]
                val = held[np.isin(y[held], classes)]
                estimator = head(c).fit(x[fit], y[fit])
                val_p = estimator.predict_proba(x[val])
                onehot = y[val, None] == classes
                row = {
                    "fold": fold,
                    "a": labels[a],
                    "b": labels[b],
                    "inner_confusions": count,
                    "outer_eligible": len(chosen),
                    "conditional_accuracy": (classes[val_p.argmax(1)] == y[val]).mean(),
                    "conditional_brier": np.mean(np.sum((val_p - onehot) ** 2, axis=1)),
                }
                if len(chosen):
                    q = estimator.predict_proba(x[chosen])
                    base = v4[np.ix_(chosen, classes)]
                    result = (1 - mix) * base + mix * q * base.sum(1, keepdims=True)
                    pairwise[np.ix_(chosen, classes)] = result
                pairs.append(row)
    probability_sets = {
        "V4": v4,
        "soft_provider": specialist,
        "pair_top2": pairwise,
        "crossfit_ranker": ranker,
    }
    base_correct = v4.argmax(1) == y
    results = []
    for name, p in probability_sets.items():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-12)
        correct = p.argmax(1) == y
        ci = interval(y, p.argmax(1), v4.argmax(1), frame.prompt_id.to_numpy(), 1000)
        results.append(
            {
                "candidate": name,
                **metrics(y, p),
                "lower": ci[0],
                "upper": ci[1],
                "corrected": (correct & ~base_correct).sum(),
                "introduced": (~correct & base_correct).sum(),
            }
        )
    pd.DataFrame(specialists).to_csv(
        OUTPUT / f"specialist_results{suffix}.csv", index=False
    )
    pd.DataFrame(pairs).to_csv(OUTPUT / f"pairwise_results{suffix}.csv", index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT / f"candidate_ranking{suffix}.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", action="store_true")
    run(parser.parse_args().topic)
