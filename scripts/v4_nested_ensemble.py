"""Fit independent encoder ensembles with nested prompt-grouped calibration."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data

ART = Path("artifacts/v4")
REPORT = Path("reports/v4")
LABELS = np.asarray(MODEL_LABELS)


def model():
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=0.015, max_iter=250, random_state=42),
    )


def log_prob(p):
    return np.log(np.clip(p, 1e-12, 1))


def ordered_log_loss(y, probabilities):
    """Score the repository's explicit, non-lexicographic class order."""
    indices = pd.Index(LABELS).get_indexer(y)
    return -log_prob(probabilities)[np.arange(len(indices)), indices].mean()


def temperature(probabilities, y):
    fit = minimize_scalar(
        lambda t: ordered_log_loss(y, softmax(log_prob(probabilities) / t, axis=1)),
        bounds=(0.5, 3.0),
        method="bounded",
    )
    return float(fit.x)


def run():
    frame, folds = load_data()
    y, groups = frame.model.to_numpy(), frame.prompt_id.to_numpy()
    encoded = []
    for path in (
        "artifacts/v2/embeddings/official_lusr.npz",
        ART / "embeddings/luar.npz",
    ):
        with np.load(path) as cached:
            np.testing.assert_array_equal(cached["ids"], frame.id)
            encoded.append(cached["vectors"])
    control = read_oof(ART / "predictions/champion_b_oof.csv", frame, folds)[0]
    result = {
        name: np.empty_like(control)
        for name in (
            "encoder_arithmetic",
            "encoder_geometric",
            "encoder_nested_weight",
            "encoder_nested_stack",
        )
    }
    choices = []
    with threadpool_limits(limits=2):
        for fold in range(5):
            train = np.flatnonzero(folds != fold)
            test = np.flatnonzero(folds == fold)
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=42)
            splits = list(inner.split(train, y[train], groups[train]))
            calibrated, heldout = [], []
            ts = []
            for data in encoded:
                nested = np.full((len(train), len(LABELS)), np.nan)
                for fit, valid in splits:
                    if set(groups[train[fit]]) & set(groups[train[valid]]):
                        raise ValueError("Inner prompt overlap")
                    nested[valid] = aligned_probabilities(
                        model().fit(data[train[fit]], y[train[fit]]), data[train[valid]]
                    )
                p = aligned_probabilities(
                    model().fit(data[train], y[train]), data[test]
                )
                t = temperature(nested, y[train])
                ts.append(t)
                calibrated.append(softmax(log_prob(nested) / t, axis=1))
                heldout.append(softmax(log_prob(p) / t, axis=1))
            fit = minimize_scalar(
                lambda a, train=train, calibrated=calibrated: ordered_log_loss(
                    y[train], a * calibrated[0] + (1 - a) * calibrated[1]
                ),
                bounds=(0, 1),
                method="bounded",
            )
            a = float(fit.x)
            stacked = LogisticRegression(C=0.02, max_iter=800).fit(
                np.column_stack([log_prob(p) for p in calibrated]), y[train]
            )
            result["encoder_arithmetic"][test] = (heldout[0] + heldout[1]) / 2
            result["encoder_geometric"][test] = weighted_geometric(*heldout, 0.5)
            result["encoder_nested_weight"][test] = (
                a * heldout[0] + (1 - a) * heldout[1]
            )
            result["encoder_nested_stack"][test] = aligned_probabilities(
                stacked, np.column_stack([log_prob(p) for p in heldout])
            )
            choices.append(
                {
                    "fold": fold,
                    "lusr_temperature": ts[0],
                    "luar_temperature": ts[1],
                    "lusr_weight": a,
                }
            )
            print(f"Nested ensemble fold {fold} complete", flush=True)
    true = pd.Index(LABELS).get_indexer(y)
    rows = []
    for name, p in result.items():
        ci = interval(true, p.argmax(1), control.argmax(1), groups, 1000)
        rows.append(
            {
                "candidate": name,
                **metrics(true, p),
                "delta_vs_B_95_lo": ci[0],
                "delta_vs_B_95_hi": ci[1],
            }
        )
        out = pd.DataFrame(p, columns=LABELS)
        out.insert(0, "prediction", LABELS[p.argmax(1)])
        out.insert(0, "fold", folds)
        out.insert(0, "id", frame.id)
        out.to_csv(ART / f"predictions/{name}.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "nested_ensembles.csv", index=False)
    pd.DataFrame(choices).to_csv(REPORT / "nested_ensemble_parameters.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
