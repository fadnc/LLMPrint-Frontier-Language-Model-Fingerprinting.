"""Bounded external-data ablation with a common regularized dense estimator."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.features.v2 import detailed_style
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import ROOT, load_data


def matrix(texts):
    """Vectorize fixed, independently computed features in a predetermined order."""
    keys = tuple(sorted(detailed_style("")))
    output = np.empty((len(texts), len(keys)), dtype=np.float32)
    for i, text in enumerate(texts):
        row = detailed_style(text)
        output[i] = [row[k] for k in keys]
    return output


def main() -> None:
    """Compare training-source ablations on the same official holdouts."""
    frame, folds = load_data()
    external = pd.read_parquet(Path("data/processed/v2/external_verified.parquet"))
    if (
        not external.eligibility_status.eq("external_verified").all()
        or external.related_to_official_risk.any()
    ):
        raise ValueError("External eligibility gate failed")
    x, x_ext = matrix(frame.text), matrix(external.text)
    y, y_ext = frame.model.to_numpy(), external.model.to_numpy()
    rng = np.random.default_rng(42)
    classes = np.asarray(MODEL_LABELS)
    pools = {
        "external_official": np.empty(0, dtype=int),
        "external_linear_all": np.arange(len(external)),
        "external_linear_quality": np.flatnonzero(external.quality_ok),
    }
    for ratio in (0.25, 0.5, 1.0):
        cap = int(2159 * ratio / external.model.nunique())
        indices = [
            rng.choice(group.index.to_numpy(), size=min(len(group), cap), replace=False)
            for _, group in external[external.quality_ok].groupby("model", sort=True)
        ]
        pools[f"external_linear_balanced_{int(ratio * 100)}"] = np.concatenate(indices)
    pools["external_linear_weighted"] = pools["external_linear_balanced_100"]
    directory = ROOT / "oof_predictions"
    for name, indices in pools.items():
        p = np.empty((len(frame), len(classes)))
        fit_times, infer_times = [], []
        with threadpool_limits(limits=2):
            for fold in range(5):
                keep, hold = folds != fold, folds == fold
                features = np.vstack([x[keep], x_ext[indices]])
                targets = np.concatenate([y[keep], y_ext[indices]])
                base = 3.0 if name.endswith("_weighted") else 1.0
                weights = np.r_[np.full(keep.sum(), base), np.ones(len(indices))]
                inverse_mass = (
                    pd.Series(weights).groupby(targets).transform("sum").to_numpy()
                )
                weights *= len(targets) / (len(classes) * inverse_mass)
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.08, solver="lbfgs", max_iter=350),
                )
                start = perf_counter()
                model.fit(features, targets, logisticregression__sample_weight=weights)
                fit_times.append(perf_counter() - start)
                start = perf_counter()
                p[hold] = aligned_probabilities(model, x[hold])
                infer_times.append(perf_counter() - start)
        predictions = classes[p.argmax(axis=1)]
        result = pd.DataFrame(p, columns=MODEL_LABELS)
        result.insert(0, "prediction", predictions)
        result.insert(0, "fold", folds)
        result.insert(0, "id", frame.id)
        path = directory / f"{name}.csv"
        result.to_csv(path, index=False)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "class_order": MODEL_LABELS,
                    "fit_seconds": fit_times,
                    "inference_seconds": infer_times,
                    "external_rows": len(indices),
                    "official_weight": base,
                    "C": 0.08,
                    "seed": 42,
                    "selection": name,
                },
                indent=2,
            )
        )
        print(name, len(indices), balanced_accuracy_score(y, predictions), flush=True)


if __name__ == "__main__":
    main()
