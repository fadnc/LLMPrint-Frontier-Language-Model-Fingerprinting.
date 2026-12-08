"""Evaluate provider specialists trained only on the corresponding outer train."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.evaluation.smoke import read_oof
from llmprint.evaluation.v2 import CLASSES, aggregate
from llmprint.models.classical.smoke import logistic
from llmprint.training.v2 import ROOT, load_data

if __name__ == "__main__":
    frame, folds = load_data()
    directory = ROOT / "oof_predictions"
    with np.load(ROOT / "embeddings/official_lusr.npz") as vectors:
        if not np.array_equal(vectors["ids"], frame.id):
            raise ValueError("Invalid LUSR cache order")
        x = vectors["vectors"]
    labels = frame.model.to_numpy()
    family = frame.model.map(MODEL_TO_PROVIDER).to_numpy()
    inputs = [
        next(directory.glob("fused-*.csv")),
        directory / "lusr.csv",
        directory / "contrastive.csv",
    ]
    base = aggregate([read_oof(p, frame, folds)[0] for p in inputs], "geometric")
    combined = base.copy()
    fit_seconds = []
    with threadpool_limits(limits=2):
        for fold in range(5):
            start = perf_counter()
            valid = folds == fold
            for provider in PROVIDERS:
                support = np.asarray(
                    [
                        i
                        for i, label in enumerate(MODEL_LABELS)
                        if MODEL_TO_PROVIDER[label] == provider
                    ]
                )
                if len(support) < 2:
                    continue
                mask = (folds != fold) & (family == provider)
                model = make_pipeline(StandardScaler(), logistic(0.08)).fit(
                    x[mask], labels[mask]
                )
                indices = np.searchsorted(model.classes_, CLASSES[support])
                specialist = model.predict_proba(x[valid])[:, indices]
                old = base[np.ix_(valid, support)]
                mass = old.sum(axis=1, keepdims=True)
                combined[np.ix_(valid, support)] = 0.65 * old + 0.35 * specialist * mass
            fit_seconds.append(perf_counter() - start)
    prediction = CLASSES[combined.argmax(axis=1)]
    print("Base", balanced_accuracy_score(labels, CLASSES[base.argmax(axis=1)]))
    print("Provider specialists", balanced_accuracy_score(labels, prediction))
    oof = pd.DataFrame(combined, columns=MODEL_LABELS)
    oof.insert(0, "prediction", prediction)
    oof.insert(0, "fold", folds)
    oof.insert(0, "id", frame.id)
    path = directory / "provider_specialists.csv"
    oof.to_csv(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"fit_seconds": fit_seconds, "specialist_weight": 0.35}, indent=2)
    )
