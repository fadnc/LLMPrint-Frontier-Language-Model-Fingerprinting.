"""Prompt-disjoint frozen probes and conditional specialists for V6."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import PROVIDER, interval, metrics
from v6_baseline import CORPUS, REPORT, ROOT, data, head, partitions
from v6_extract import CACHE, digest_text
from v31a_claude_specialist import CLAUDE, blend

from llmprint.constants import MODEL_LABELS


def read(name, mode="mean"):
    return np.load(CACHE / f"{name}_{mode}.npy", mmap_mode="r")


def represent(matrix, layers):
    return np.concatenate(
        [matrix[number - 1].astype(np.float32) for number in layers], axis=1
    )


def conditional(base, p, columns, ratio):
    result = base.copy()
    scope = base[:, columns]
    result[:, columns] = (1 - ratio) * scope + ratio * p * scope.sum(1, keepdims=True)
    return result


def classifier(train, y, valid, kind="linear", balanced=False):
    transform = [StandardScaler()]
    if kind == "pca":
        transform.append(
            PCA(n_components=64, svd_solver="randomized", random_state=117)
        )
    estimator = (
        MLPClassifier(
            hidden_layer_sizes=(64,),
            alpha=0.03,
            random_state=117,
            max_iter=40,
            early_stopping=False,
        )
        if kind == "mlp"
        else LogisticRegression(
            C=0.12, max_iter=300, class_weight="balanced" if balanced else None
        )
    )
    model = make_pipeline(*transform, estimator).fit(train, y)
    return model.predict_proba(valid)


def fixed_budget(external, size, seed):
    random = external.sample(frac=1, random_state=seed)
    order = random.groupby(["dataset_id", "model"], sort=False).cumcount()
    # One deterministic permutation is shared by every budget.
    order = random.groupby("prompt_ancestry_id", sort=False).cumcount() + 0.001 * order
    return order.sort_values(kind="stable").index.to_numpy()[:size]


def weights_for(frame, mode, seed):
    keys = {
        "class": ["model"],
        "source": ["dataset_id"],
        "prompt": ["prompt_ancestry_id"],
        "joint": ["dataset_id", "model"],
    }
    if mode not in keys:
        return None
    cardinality = (
        frame.groupby(keys[mode], dropna=False).model.transform("size").to_numpy()
    )
    probability = normalize((1 / cardinality)[None], norm="l1")[0]
    return np.random.default_rng(seed).choice(
        len(frame), len(frame), p=probability, replace=True
    )


def stats(name, env, y, p, base, official, conditional_ba=None):
    pred, old = p.argmax(1), base.argmax(1)
    low, high = interval(y, pred, old, official.prompt_id.to_numpy(), 1000)
    row = {
        "experiment": name,
        "environment": env,
        **metrics(y, p),
        "delta": balanced_accuracy_score(y, pred) - balanced_accuracy_score(y, old),
        "low": low,
        "high": high,
        "conditional_ba": conditional_ba,
        "corrected": int(((pred == y) & (old != y)).sum()),
        "introduced": int(((pred != y) & (old == y)).sum()),
        "corrected_cross_provider": int(
            ((PROVIDER[pred] == PROVIDER[y]) & (PROVIDER[old] != PROVIDER[y])).sum()
        ),
        "introduced_cross_provider": int(
            ((PROVIDER[pred] != PROVIDER[y]) & (PROVIDER[old] == PROVIDER[y])).sum()
        ),
    }
    ranks = np.argsort(p, axis=1)[:, ::-1]
    for k in (2, 3):
        hits = (ranks[:, :k] == y[:, None]).any(1)
        row[f"balanced_top{k}"] = np.mean([hits[y == c].mean() for c in np.unique(y)])
    row["per_class_recall"] = json.dumps(
        dict(
            zip(
                MODEL_LABELS,
                recall_score(
                    y,
                    pred,
                    labels=np.arange(len(MODEL_LABELS)),
                    average=None,
                    zero_division=0,
                ).tolist(),
                strict=True,
            )
        )
    )
    for group in np.unique(PROVIDER):
        classes = np.flatnonzero(PROVIDER == group)
        mask = np.isin(y, classes)
        row[f"provider_conditional_{group}"] = (
            balanced_accuracy_score(y[mask], classes[p[mask][:, classes].argmax(1)])
            if len(classes) > 1
            else 1.0
        )
    words = official.text.str.split().str.len().to_numpy()
    for lower, upper in ((0, 75), (75, 125), (125, 175), (175, 10000)):
        mask = (words >= lower) & (words < upper)
        row[f"length_delta_{lower}"] = balanced_accuracy_score(
            y[mask], pred[mask]
        ) - balanced_accuracy_score(y[mask], old[mask])
    np.save(ROOT / "predictions" / f"{env}_{name}.npy", p)
    return row


def run_claude(official, y, base, v4, folds, env, old, x, prior, external):
    cfg = yaml.safe_load(Path("configs/v6/training.yaml").read_text())
    labels = pd.Index(CLAUDE)
    cy = labels.get_indexer(official.model)
    external = external.loc[external.model.isin(CLAUDE)].copy()
    selected = fixed_budget(external, len(external), cfg["seed"])
    old_y = labels.get_indexer(old.model)
    layer_x = represent(read("official"), [6, 12])
    layer_prior = represent(read("v5source"), [6, 12])
    layer_ext = represent(read("external"), [6, 12])
    ext_final = read("external")[-1].astype(np.float32)
    arms = [
        (f"budget_{n}", n, "natural", False, cfg["seed"])
        for n in cfg["external_budgets"]
    ]
    arms += [
        (f"sampling_{mode}", 10000, mode, False, cfg["seed"])
        for mode in ("class", "source", "prompt", "joint", "adapt")
    ]
    arms += [
        ("factor_A", 0, "natural", False, 117),
        ("factor_B", 21005, "natural", False, 117),
        ("factor_C", 0, "natural", True, 117),
        ("factor_D", 21005, "natural", True, 117),
        ("repeat_full", 21005, "natural", False, 619),
    ]
    if env != "original":
        arms = [
            a
            for a in arms
            if a[0]
            in {"factor_A", "factor_B", "factor_C", "factor_D", "sampling_joint"}
        ]
    rows = []
    for name, budget, sampling, multi, seed in arms:
        sample = selected[:budget]
        e = external.loc[sample]
        if budget:
            e_vectors = (layer_ext if multi else ext_final)[sample]
            e_labels = labels.get_indexer(e.model)
        else:
            e_vectors = layer_prior if multi else prior
            e_labels = old_y
        inside = layer_x if multi else x
        p = np.zeros((len(y), len(CLAUDE)))
        for fold in np.unique(folds):
            held = folds == fold
            train = ~held & (cy >= 0)
            xx = np.vstack([inside[train], e_vectors])
            yy = np.r_[cy[train], e_labels]
            w = weights_for(e, sampling, seed + int(fold)) if budget else None
            pick = None if w is None else np.r_[np.arange(train.sum()), train.sum() + w]
            if sampling == "adapt":
                p[held] = head(
                    inside[train],
                    cy[train],
                    inside[held],
                    seed + fold,
                    external=(e_vectors, e_labels),
                )
            else:
                p[held] = head(xx, yy, inside[held], seed + fold, weights=pick)
        full = blend(v4, p, 0.30)
        rows.append(
            {
                "external_rows": budget or len(old),
                "sampling": sampling,
                "seed": seed,
                **stats(
                    name,
                    env,
                    y,
                    full,
                    base,
                    official,
                    balanced_accuracy_score(cy[cy >= 0], p[cy >= 0].argmax(1)),
                ),
            }
        )
        print(env, name, rows[-1]["balanced_accuracy"], flush=True)
    return rows


def features(official, external, layers, mode):
    xi = represent(read("official", mode), layers)
    xe = represent(read("external", mode), layers)
    return xi, xe


def representation_diagnostics(official, y, external, xi, xe):
    # Class-matched source nearest neighbour, known prompt probe and topic cross-prompt nearest neighbour.
    rng = np.random.default_rng(117)
    ii = []
    ee = []
    for label in external.model.unique():
        off = np.flatnonzero(official.model.eq(label))
        ext = np.flatnonzero(external.model.eq(label))
        k = min(25, len(off), len(ext))
        ii.extend(rng.choice(off, k, replace=False))
        ee.extend(rng.choice(ext, k, replace=False))
    stacked = normalize(np.vstack([xi[ii], xe[ee]]))
    ll = np.r_[official.model.iloc[ii], external.model.iloc[ee]]
    s = stacked @ stacked.T
    s[ll[:, None] != ll[None, :]] = -np.inf
    np.fill_diagonal(s, -np.inf)
    domain = np.r_[np.zeros(len(ii)), np.ones(len(ee))]
    source = (domain[s.argmax(1)] == domain).mean()
    f = normalize(xi)
    similarity = f @ f.T
    group = official.prompt_id.to_numpy()
    topics = official.prompt_id.map(
        pd.read_csv("reports/v5/topic_partition_571.csv").set_index("prompt_id").topic
    ).to_numpy()
    np.fill_diagonal(similarity, -np.inf)
    same_group = group[:, None] == group[None, :]
    same_class = y[:, None] == y[None, :]
    prompt_similarity = np.where(same_class, -np.inf, similarity)
    prompt = (group[prompt_similarity.argmax(1)] == group).mean()
    topic_similarity = np.where(same_group, -np.inf, similarity)
    topic = (topics[topic_similarity.argmax(1)] == topics).mean()
    separation = (
        similarity[same_class & ~same_group].mean()
        - similarity[~same_class & ~same_group].mean()
    )
    return {
        "prompt_1nn_cross_class": prompt,
        "topic_1nn_cross_prompt": topic,
        "source_1nn_matched_class": source,
        "class_cosine_gap": separation,
    }


def run_layers(official, y, base, folds, env, external):
    rows = []
    diag = []
    cases = (
        [
            (f"{mode}_{i}", mode, [i], "linear")
            for mode in ("mean", "cls")
            for i in range(1, 13)
        ]
        if env == "original"
        else []
    )
    cases += [
        ("middle_late_concat", "mean", [6, 12], "linear"),
        ("early_middle_late", "mean", [3, 6, 12], "linear"),
        ("pca_concat", "mean", [6, 12], "pca"),
        ("mlp_concat", "mean", [6, 12], "mlp"),
    ]
    cached = {}
    for name, mode, layers, kind in cases:
        xi = represent(read("official", mode), layers)
        p = np.zeros_like(base)
        for fold in np.unique(folds):
            held = folds == fold
            p[held] = classifier(xi[~held], y[~held], xi[held], kind)
        rows.append(stats(name, env, y, p, base, official))
        rows.append(
            stats(name + "_blend", env, y, 0.8 * base + 0.2 * p, base, official)
        )
        if env == "original" and kind == "linear":
            xe = represent(read("external", mode), layers)
            diag.append(
                {
                    "representation": name,
                    **representation_diagnostics(official, y, external, xi, xe),
                }
            )
        if name in {"mean_6", "mean_12"}:
            cached[name] = p
        print(env, name, rows[-2]["balanced_accuracy"], flush=True)
    if len(cached) == 2:
        p = (cached["mean_6"] + cached["mean_12"]) / 2
        rows.append(stats("middle_late_probability", env, y, p, base, official))
        rows.append(
            stats(
                "middle_late_probability_blend",
                env,
                y,
                0.8 * base + 0.2 * p,
                base,
                official,
            )
        )
    return rows, diag


def run_provider_google(official, y, base, folds, env, external):
    rows = []
    labels = ["gemini-3.6-flash", "gemini-3.8-flash"]
    columns = pd.Index(MODEL_LABELS).get_indexer(labels)
    binary = pd.Index(labels).get_indexer(official.model)
    e = pd.Index(labels).get_indexer(external.model)
    for layers in ([6], [12], [6, 12]):
        xi, xe = features(official, external, layers, "mean")
        for arm in ("official", "external", "pooled"):
            pp = np.empty((len(y), 2))
            for fold in np.unique(folds):
                held = folds == fold
                train = ~held & (binary >= 0)
                xx = {
                    "official": xi[train],
                    "external": xe[e >= 0],
                    "pooled": np.vstack([xi[train], xe[e >= 0]]),
                }[arm]
                yy = {
                    "official": binary[train],
                    "external": e[e >= 0],
                    "pooled": np.r_[binary[train], e[e >= 0]],
                }[arm]
                pp[held] = classifier(xx, yy, xi[held], balanced=True)
            candidate = conditional(base, pp, columns, 0.30)
            outside = np.setdiff1d(np.arange(base.shape[1]), columns)
            np.testing.assert_array_equal(candidate[:, outside], base[:, outside])
            name = f"google_{arm}_{'-'.join(map(str, layers))}"
            rows.append(
                stats(
                    name,
                    env,
                    y,
                    candidate,
                    base,
                    official,
                    balanced_accuracy_score(
                        binary[binary >= 0], pp[binary >= 0].argmax(1)
                    ),
                )
            )
    xi = represent(read("official"), [6, 12])
    pp = np.empty((len(y), len(np.unique(PROVIDER))))
    for fold in np.unique(folds):
        held = folds == fold
        pp[held] = classifier(xi[~held], PROVIDER[y[~held]], xi[held])
    original = np.column_stack(
        [base[:, PROVIDER == i].sum(1) for i in range(pp.shape[1])]
    )
    correction = 0.8 * original + 0.2 * pp
    candidate = base * (correction / original.clip(1e-15))[:, PROVIDER]
    candidate /= candidate.sum(1, keepdims=True)
    rows.append(stats("provider_soft", env, y, candidate, base, official))
    return rows


def main(mode):
    torch.set_num_threads(2)
    official, y, original, x, old, prior = data()
    external = pd.read_parquet(CORPUS / "publisher_attested.parquet")
    expected = {
        "official": (official.id, official.text),
        "external": (external.record_id, external.text),
        "v5source": (old.id, old.text),
    }
    for key, (ids, text) in expected.items():
        marker = json.loads((CACHE / f"{key}.json").read_text())
        if marker["fingerprint"] != digest_text(ids, text):
            raise ValueError(f"Cached feature rows mismatch for {key}")
    summary = REPORT / f"{mode}_results.csv"
    old_results = (
        pd.read_csv(summary, dtype={"environment": str}) if summary.exists() else None
    )
    results = old_results.to_dict("records") if old_results is not None else []
    completed = set(old_results.environment) if old_results is not None else set()
    diagnostics = REPORT / "representation_diagnostics.csv"
    diag = (
        pd.read_csv(diagnostics).to_dict("records")
        if mode == "layers" and "original" in completed and diagnostics.exists()
        else []
    )
    with threadpool_limits(limits=2):
        for env, folds, v4 in partitions(official, original):
            if env in completed:
                continue
            base = pd.read_csv(
                ROOT / "predictions" / f"v5_{env}.csv", dtype={"id": str}
            )
            np.testing.assert_array_equal(base.id, official.id)
            base = base[list(MODEL_LABELS)].to_numpy()
            if mode == "claude":
                results += run_claude(
                    official, y, base, v4, folds, env, old, x, prior, external
                )
            elif mode == "layers":
                result, measured = run_layers(official, y, base, folds, env, external)
                results += result
                diag += measured
            else:
                results += run_provider_google(official, y, base, folds, env, external)
            if diag:
                pd.DataFrame(diag).to_csv(diagnostics, index=False)
            temporary = summary.with_suffix(".tmp")
            pd.DataFrame(results).to_csv(temporary, index=False)
            temporary.replace(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("claude", "layers", "providers"))
    main(cli.parse_args().mode)
