"""Evaluate layer mixtures, probability stacking and provider calibration."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from v6_train import (
    PROVIDER,
    REPORT,
    ROOT,
    classifier,
    data,
    partitions,
    read,
    represent,
    stats,
)

from llmprint.constants import MODEL_LABELS


def temperature(p: np.ndarray, value: float) -> np.ndarray:
    scaled = p.clip(1e-12) ** (1 / value)
    return scaled / scaled.sum(axis=1, keepdims=True)


def run() -> None:
    """Cross-fit every learned probability transform inside the outer fold."""
    official, y, original, *_ = data()
    groups = official.prompt_id.to_numpy()
    features = [represent(read("official"), [layer]) for layer in (6, 12)]
    provider_features = np.concatenate(features, axis=1)
    provider_y = PROVIDER[y]
    rows = []
    with threadpool_limits(limits=2):
        for env, folds, _ in partitions(official, original):
            frame = pd.read_csv(
                ROOT / "predictions" / f"v5_{env}.csv", dtype={"id": str}
            )
            np.testing.assert_array_equal(frame.id, official.id)
            base = frame[list(MODEL_LABELS)].to_numpy()
            mixture, stack = np.zeros_like(base), np.zeros_like(base)
            provider = np.zeros((len(y), len(np.unique(PROVIDER))))
            for fold in np.unique(folds):
                train, held = (
                    np.flatnonzero(folds != fold),
                    np.flatnonzero(folds == fold),
                )
                inner = np.empty((2, len(train), base.shape[1]))
                provider_inner = np.empty_like(provider[train])
                for fit, valid in GroupKFold(3).split(train, y[train], groups[train]):
                    for i, x in enumerate(features):
                        inner[i, valid] = classifier(
                            x[train[fit]], y[train[fit]], x[train[valid]]
                        )
                    provider_inner[valid] = classifier(
                        provider_features[train[fit]],
                        provider_y[train[fit]],
                        provider_features[train[valid]],
                    )
                outer = [classifier(x[train], y[train], x[held]) for x in features]
                weight = min(
                    (0.25, 0.5, 0.75),
                    key=lambda w: log_loss(y[train], w * inner[0] + (1 - w) * inner[1]),
                )
                mixture[held] = weight * outer[0] + (1 - weight) * outer[1]
                design = np.log(np.concatenate(list(inner), axis=1).clip(1e-12))
                model = LogisticRegression(C=0.1, max_iter=400).fit(design, y[train])
                stack[held] = model.predict_proba(
                    np.log(np.concatenate(outer, axis=1).clip(1e-12))
                )
                t = min(
                    (0.85, 1.0, 1.2),
                    key=lambda value: log_loss(
                        provider_y[train], temperature(provider_inner, value)
                    ),
                )
                provider[held] = temperature(
                    classifier(
                        provider_features[train],
                        provider_y[train],
                        provider_features[held],
                    ),
                    t,
                )
            original_provider = np.column_stack(
                [base[:, PROVIDER == i].sum(1) for i in range(provider.shape[1])]
            )
            target = 0.8 * original_provider + 0.2 * provider
            corrected = base * (target / original_provider.clip(1e-15))[:, PROVIDER]
            corrected /= corrected.sum(1, keepdims=True)
            for name, p in (("nested_mixture", mixture), ("nested_stack", stack)):
                rows.append(stats(name, env, y, p, base, official))
                rows.append(
                    stats(name + "_blend", env, y, 0.8 * base + 0.2 * p, base, official)
                )
            row = stats("provider_calibrated", env, y, corrected, base, official)
            row.update(
                provider_head_accuracy=(provider.argmax(1) == provider_y).mean(),
                provider_head_log_loss=log_loss(provider_y, provider),
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(REPORT / "nested_results.csv", index=False)
            print(
                env,
                [(r["experiment"], r["balanced_accuracy"]) for r in rows[-5:]],
                flush=True,
            )


if __name__ == "__main__":
    run()
