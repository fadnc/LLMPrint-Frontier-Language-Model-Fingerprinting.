"""Official-fold comparison, exploratory ensembles, and paired diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
)

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.evaluation.smoke import bootstrap, read_oof
from llmprint.training.v2 import REPORTS, ROOT, load_data

CLASSES = np.asarray(MODEL_LABELS)


def aggregate(matrices, method: str) -> np.ndarray:
    """Aggregate aligned class arrays using arithmetic, rank, or log averaging."""
    if method == "rank":
        combined = np.mean([rankdata(m, axis=1) for m in matrices], axis=0)
    elif method == "geometric":
        combined = np.exp(np.log(np.clip(matrices, 1e-9, 1)).mean(axis=0))
    elif method == "arithmetic":
        combined = np.mean(matrices, axis=0)
    else:
        raise ValueError(f"Unknown aggregation {method}")
    return combined / combined.sum(axis=1, keepdims=True)


def paired_interval(truth, left, right, groups, seed=42) -> tuple[float, float]:
    """Prompt-bootstrap paired balanced-accuracy differences."""
    _, indices = np.unique(groups, return_inverse=True)
    classes = pd.Categorical(truth, categories=MODEL_LABELS).codes
    support = np.zeros((indices.max() + 1, len(CLASSES)))
    difference = support.copy()
    np.add.at(support, (indices, classes), 1)
    delta = (truth == left).astype(int) - (truth == right).astype(int)
    np.add.at(difference, (indices, classes), delta)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(support), np.full(len(support), 1 / len(support)), size=2000
    )
    rates = ((weights @ difference) / (weights @ support)).mean(axis=1)
    return tuple(np.quantile(rates, [0.025, 0.975]))


def summarize() -> pd.DataFrame:
    """Evaluate saved OOF outputs under the common official validation population."""
    frame, folds = load_data()
    y, groups = frame.model.to_numpy(), frame.prompt_id.to_numpy()
    directory = ROOT / "oof_predictions"
    REPORTS.mkdir(parents=True, exist_ok=True)
    details = REPORTS / "tables"
    details.mkdir(exist_ok=True)
    baseline_candidates = sorted(directory.glob("fused-*.csv"))
    if not baseline_candidates:
        raise FileNotFoundError("Run isolated V1 reproduction first")
    baseline = read_oof(baseline_candidates[-1], frame, folds)
    original = sorted(Path("artifacts/oof_predictions").glob("fused-*.csv"))
    if original:
        v1 = read_oof(original[-1], frame, folds)
        agreement = np.mean(v1[1] == baseline[1])
        difference = np.max(np.abs(v1[0] - baseline[0]))
        (REPORTS / "baseline_reproduction.md").write_text(
            f"# V1 reproduction\n\nSame five grouped folds, sample-wise label agreement "
            f"{agreement:.2%}, and maximum probability difference {difference:.3g}. "
            "V1 used character 3–5, word 1–2, stylometry 0.04, and logistic C=4. "
            "The user-provided historical public Kaggle score was 34.80%.\n",
            encoding="utf-8",
        )
    arrays = {"fused": baseline[0]}
    metadata = {
        "fused": json.loads(baseline_candidates[-1].with_suffix(".json").read_text())
    }
    for path in directory.glob("*.csv"):
        if "-" in path.stem or not path.with_suffix(".json").is_file():
            continue
        arrays[path.stem] = read_oof(path, frame, folds)[0]
        metadata[path.stem] = json.loads(path.with_suffix(".json").read_text())
    ensemble_candidates = {
        "style_lexical": ["fused", "contextual", "lexical"],
        "style_encoder": ["fused", "contextual", "lexical", "lusr"],
        "encoder_lexical": ["lexical", "lusr"],
        "encoder_only": ["lusr", "contrastive"],
        "lexical_style_encoder": ["fused", "lusr", "contrastive"],
    }
    ensembles = {}
    for family, components in ensemble_candidates.items():
        if set(components).issubset(arrays):
            for method in ("rank", "geometric", "arithmetic"):
                name = f"{family}_{method}"
                arrays[name] = aggregate([arrays[c] for c in components], method)
                ensembles[name] = {"components": components, "method": method}
    rows = []
    recall_tables = []
    bins = pd.cut(frame.text.str.split().str.len(), [0, 75, 125, 175, np.inf])
    for name, p in arrays.items():
        p = p / p.sum(axis=1, keepdims=True)
        pred = CLASSES[p.argmax(axis=1)]
        correct = pred == y
        confidence = p.max(axis=1)
        band = np.minimum((confidence * 10).astype(int), 9)
        provider_y = frame.model.map(MODEL_TO_PROVIDER)
        provider_p = pd.Series(pred).map(MODEL_TO_PROVIDER)
        ece = sum(
            np.mean(band == b)
            * abs(correct[band == b].mean() - confidence[band == b].mean())
            for b in np.unique(band)
        )
        fold_scores = [
            balanced_accuracy_score(y[folds == i], pred[folds == i]) for i in range(5)
        ]
        class_codes = pd.Categorical(y, categories=MODEL_LABELS).codes
        top = p.argsort(axis=1)
        low, high = bootstrap(y, pred, groups)
        delta_low, delta_high = paired_interval(y, pred, baseline[1], groups)
        classification = pd.DataFrame(
            classification_report(
                y,
                pred,
                labels=MODEL_LABELS,
                output_dict=True,
                zero_division=0,
            )
        ).T
        classification.to_csv(details / f"{name}_class_report.csv")
        pd.DataFrame(
            confusion_matrix(y, pred, labels=CLASSES), index=CLASSES, columns=CLASSES
        ).to_csv(details / f"{name}_confusion.csv")
        pd.DataFrame(
            confusion_matrix(provider_y, provider_p, labels=PROVIDERS),
            index=PROVIDERS,
            columns=PROVIDERS,
        ).to_csv(details / f"{name}_provider_confusion.csv")
        recall_tables.append(
            classification.loc[list(MODEL_LABELS), "recall"].rename(name)
        )
        by_length = []
        for interval in bins.cat.categories:
            mask = bins == interval
            by_length.append(
                {
                    "band": interval,
                    "rows": mask.sum(),
                    "accuracy": correct[mask].mean(),
                    "balanced_accuracy": balanced_accuracy_score(y[mask], pred[mask]),
                }
            )
        pd.DataFrame(by_length).to_csv(details / f"{name}_by_length.csv", index=False)
        dependencies = metadata.get(name, {}).get(
            "components", ensembles.get(name, {}).get("components", [])
        )
        total_fit = sum(metadata.get(name, {}).get("fit_seconds", [])) + sum(
            sum(metadata.get(component, {}).get("fit_seconds", []))
            for component in dependencies
        )
        rows.append(
            {
                "model": name,
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "fold_mean": np.mean(fold_scores),
                "fold_sd": np.std(fold_scores),
                "accuracy": correct.mean(),
                "macro_f1": classification.loc["macro avg", "f1-score"],
                "macro_precision": classification.loc["macro avg", "precision"],
                "provider_accuracy": (provider_y == provider_p).mean(),
                **{
                    f"top{k}": (top[:, -k:] == class_codes[:, None]).any(axis=1).mean()
                    for k in (2, 3, 5)
                },
                "log_loss": log_loss(
                    y, p[:, CLASSES.argsort()], labels=sorted(CLASSES)
                ),
                "ece": ece,
                "grouped_ci_low": low,
                "grouped_ci_high": high,
                "delta_ci_low": delta_low,
                "delta_ci_high": delta_high,
                "fit_seconds": total_fit,
                "inference_seconds": sum(
                    metadata.get(name, {}).get("inference_seconds", [])
                ),
                "artifact_bytes": sum(metadata.get(name, {}).get("artifact_sizes", [])),
                "status": "exploratory_ensemble"
                if name in ensembles or name.startswith("rerank_")
                else "complete",
            }
        )
    result = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)
    for path in ("model_comparison.csv", "metrics.csv"):
        result.to_csv(REPORTS / path, index=False)
    result[
        result.model.isin(
            ["dense", "contextual", "lexical", "lusr", "contrastive", "fused"]
        )
    ].to_csv(REPORTS / "feature_ablation.csv", index=False)
    result[result.model.str.startswith("external_") | result.model.eq("dense")].to_csv(
        REPORTS / "external_data_ablation.csv", index=False
    )
    pd.concat(recall_tables, axis=1).to_csv(details / "recall_comparison.csv")
    (REPORTS / "ensembles.json").write_text(
        json.dumps(ensembles, indent=2), encoding="utf-8"
    )
    return result
