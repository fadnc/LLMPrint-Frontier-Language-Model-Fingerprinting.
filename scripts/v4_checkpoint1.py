"""Execute the V4 champion audit and historical distribution-shift replay."""

import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.data.v2 import normalized
from llmprint.training.v2 import load_data
from llmprint.v4.replay import HistoricalReplay, sha256, verify_champion

REPORT = Path("reports/v4")
ART = Path("artifacts/v4/predictions")
CLASSES = np.asarray(MODEL_LABELS)
PROVIDER = np.array([PROVIDERS.index(MODEL_TO_PROVIDER[c]) for c in CLASSES])


def metrics(y, p):
    pred = p.argmax(1)
    conf = p.max(1)
    bins = np.minimum((10 * conf).astype(int), 9)
    provider = np.column_stack(
        [p[:, PROVIDER == i].sum(1) for i in range(len(PROVIDERS))]
    )
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "provider_accuracy": (provider.argmax(1) == PROVIDER[y]).mean(),
        "top3": (np.argpartition(p, -3, axis=1)[:, -3:] == y[:, None]).any(1).mean(),
        "log_loss": -np.log(p[np.arange(len(y)), y].clip(1e-15)).mean(),
        "brier": (np.square(p).sum(1) - 2 * p[np.arange(len(y)), y] + 1).mean(),
        "ece_10": np.abs(
            np.bincount(bins, weights=conf - (pred == y), minlength=10)
        ).sum()
        / len(y),
    }


def interval(y, pred, control, prompts, draws):
    _, groups = np.unique(prompts, return_inverse=True)
    sizes = np.zeros((groups.max() + 1, len(CLASSES)))
    delta = sizes.copy()
    np.add.at(sizes, (groups, y), 1)
    np.add.at(delta, (groups, y), (pred == y).astype(int) - (control == y))
    n = len(sizes)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    sampled_support = counts @ sizes
    differences = (counts @ delta / np.maximum(sampled_support, 1)).sum(1)
    return np.quantile(differences / (sampled_support > 0).sum(1), [0.025, 0.975])


def subsets(frame, rows, config):
    for seed in config["batch_seeds"]:
        rng = np.random.default_rng(seed)
        for fraction in config["coverage"][1:]:
            by_prompt = frame.iloc[rows].groupby("prompt_id").indices.values()
            subset = np.concatenate(
                [
                    rng.choice(
                        rows[group], max(1, round(len(group) * fraction)), replace=False
                    )
                    for group in by_prompt
                ]
            )
            yield f"coverage_{fraction:g}", seed, np.sort(subset)
        for fraction in config["majority_retention"][1:]:
            # Rotate affected classes across repeats. Keep positive support for all labels.
            affected = {CLASSES[i] for i in rng.choice(len(CLASSES), 9, replace=False)}
            subset = np.concatenate(
                [
                    rng.choice(
                        rows[group], max(1, round(len(group) * fraction)), replace=False
                    )
                    if label in affected
                    else rows[group]
                    for label, group in frame.iloc[rows]
                    .groupby("model")
                    .indices.items()
                ]
            )
            yield f"class_retention_{fraction:g}", seed, np.sort(subset)


def main():
    start = perf_counter()
    config = yaml.safe_load(Path("configs/v4/evaluation.yaml").read_text())
    hashes = verify_champion()
    frame, folds = load_data()
    y = pd.Index(CLASSES).get_indexer(frame.model)
    words = frame.text.str.split().str.len()
    prompts = frame.prompt_id.to_numpy()
    REPORT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    audit = {
        "rows": len(frame),
        "groups": int(frame.prompt_id.nunique()),
        "classes": frame.model.value_counts().to_dict(),
        "providers": frame.model.map(MODEL_TO_PROVIDER).value_counts().to_dict(),
        "group_sizes": frame.groupby("prompt_id").size().value_counts().to_dict(),
        "words": {
            "min": int(words.min()),
            "median": float(words.median()),
            "max": int(words.max()),
            "between_40_and_250": int(words.between(40, 250).sum()),
        },
        "exact_normalized_duplicate_rows": int(
            frame.text.map(normalized).duplicated(keep=False).sum()
        ),
        "multiline": int(frame.text.str.contains("\n").sum()),
        "markdown_headings": int(frame.text.str.contains(r"(?m)^\s*#{1,6} ").sum()),
        "fenced_code": int(frame.text.str.contains(r"`{3}").sum()),
    }
    (REPORT / "dataset_counts.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    replay = HistoricalReplay(frame, folds)
    baseline = pd.DataFrame(replay.b, columns=CLASSES)
    baseline.insert(0, "prediction", CLASSES[replay.b.argmax(1)])
    baseline.insert(0, "fold", folds)
    baseline.insert(0, "id", frame.id)
    baseline.to_csv(ART / "champion_b_oof.csv", index=False)
    condition = defaultdict(list)
    invariance = []
    with threadpool_limits(limits=config["threads"]):
        for fold in range(5):
            replay.fit_fold(fold)
            full = np.flatnonzero(folds == fold)
            original = replay.predict(full)
            condition[("original", 42)].append((full, original))
            for key, p in original.items():
                expected = replay.expected[key][full]
                np.testing.assert_allclose(p, expected, rtol=1e-7, atol=1e-9)
            single = replay.predict(full, singleton=True)
            condition[("singleton", 42)].append((full, single))
            conditions = [
                ("order", full[::-1], replay.predict(full[::-1])),
                ("singleton", full, single),
            ]
            for name, seed, batch in subsets(frame, full, config):
                prediction = replay.predict(batch)
                condition[(name, seed)].append((batch, prediction))
                if seed == config["batch_seeds"][0]:
                    conditions.append((name, batch, prediction))
            for scenario, batch, prediction in conditions:
                for name, p in prediction.items():
                    delta = np.abs(p - replay.expected[name][batch])
                    invariance.append(
                        {
                            "condition": scenario,
                            "fold": fold,
                            "variant": name,
                            "rows": len(batch),
                            "mean_absolute_probability_delta": delta.mean(),
                            "max_absolute_probability_delta": delta.max(),
                            "label_change_rate": (
                                p.argmax(1) != replay.expected[name][batch].argmax(1)
                            ).mean(),
                        }
                    )
            print(f"Historical replay fold {fold} complete", flush=True)
    for low, high in zip(
        config["length_word_edges"][:-1], config["length_word_edges"][1:], strict=True
    ):
        rows = np.flatnonzero((words >= low) & (words < high))
        condition[(f"length_{low}_{high}", 42)].append(
            (rows, {k: p[rows] for k, p in replay.expected.items()})
        )

    summary, per_class, confusion = [], [], []
    for (name, seed), results in condition.items():
        rows = np.concatenate([r for r, _ in results])
        for variant in replay.expected:
            p = np.concatenate([part[variant] for _, part in results])
            b = np.concatenate([part["B"] for _, part in results])
            actual = y[rows]
            low, high = interval(
                actual,
                p.argmax(1),
                b.argmax(1),
                prompts[rows],
                config["bootstrap_draws"],
            )
            summary.append(
                {
                    "environment": name,
                    "seed": seed,
                    "variant": variant,
                    "rows": len(rows),
                    "class_support": len(np.unique(actual)),
                    **metrics(actual, p),
                    "paired_delta_lower_95": low,
                    "paired_delta_upper_95": high,
                }
            )
            matrix = confusion_matrix(
                actual, p.argmax(1), labels=np.arange(len(CLASSES))
            )
            for i, label in enumerate(CLASSES):
                support = int(matrix[i].sum())
                per_class.append(
                    {
                        "environment": name,
                        "seed": seed,
                        "variant": variant,
                        "model": label,
                        "recall": matrix[i, i] / support if support else np.nan,
                        "support": support,
                    }
                )
                if seed == 42:
                    confusion.extend(
                        (name, variant, label, guess, int(matrix[i, j]))
                        for j, guess in enumerate(CLASSES)
                    )
    measured = pd.DataFrame(summary)
    measured.to_csv(REPORT / "validation_comparison.csv", index=False)
    measured[["environment", "seed", "variant", "log_loss", "brier", "ece_10"]].to_csv(
        REPORT / "calibration_metrics.csv", index=False
    )
    pd.DataFrame(per_class).to_csv(REPORT / "per_class_metrics.csv", index=False)
    pd.DataFrame(
        confusion,
        columns=["environment", "variant", "true_model", "prediction", "count"],
    ).to_csv(REPORT / "confusion_matrices.csv", index=False)
    pd.DataFrame(invariance).to_csv(REPORT / "robustness_results.csv", index=False)
    env = measured.groupby(["variant", "environment"]).balanced_accuracy.mean()
    env.groupby(level=0).agg(["min", "mean", "std"]).to_csv(
        REPORT / "environment_summary.csv"
    )
    manifest = {
        "champion": hashes,
        "train_sha256": sha256(Path("data/raw/train.csv")),
        "folds_sha256": sha256(Path("data/splits/grouped_folds.csv")),
        "champion_oof_sha256": sha256(ART / "champion_b_oof.csv"),
        "class_order": MODEL_LABELS,
        "duration_seconds": perf_counter() - start,
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "settings": config,
    }
    (REPORT / "execution_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(env.unstack(0).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
