"""Compare a cross-entropy head and cross-prompt contrastive multitask head."""

import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score

from llmprint.constants import MODEL_LABELS
from llmprint.models.contrastive.v2 import StyleHead
from llmprint.training.v2 import ROOT, load_data

if __name__ == "__main__":
    from pathlib import Path

    cfg = yaml.safe_load(Path("configs/experiments/v2/contrastive.yaml").read_text())
    frame, folds = load_data()
    with np.load(ROOT / "embeddings/official_lusr.npz") as cached:
        if not np.array_equal(frame.id, cached["ids"]):
            raise ValueError("Embedding cache IDs differ from official training")
        x = cached["vectors"]
    y, groups = frame.model.to_numpy(), frame.prompt_id.to_numpy()
    for name in ("frozen_mlp", "contrastive"):
        probs = np.empty((len(frame), len(MODEL_LABELS)))
        fit, infer, sizes, histories = [], [], [], []
        for fold in range(5):
            train, valid = folds != fold, folds == fold
            start = perf_counter()
            model = StyleHead(cfg, cfg["seed"] + fold, name == "contrastive")
            model.fit(x[train], y[train], groups[train])
            fit.append(perf_counter() - start)
            path = ROOT / "checkpoints" / f"{name}-fold{fold}.joblib"
            joblib.dump(model, path, compress=3)
            sizes.append(path.stat().st_size)
            histories.append(model.history_)
            start = perf_counter()
            probs[valid] = model.predict_proba(x[valid])
            infer.append(perf_counter() - start)
            pred = np.asarray(MODEL_LABELS)[probs[valid].argmax(axis=1)]
            print(name, fold, balanced_accuracy_score(y[valid], pred), flush=True)
        oof = pd.DataFrame(probs, columns=MODEL_LABELS)
        oof.insert(0, "prediction", np.asarray(MODEL_LABELS)[probs.argmax(axis=1)])
        oof.insert(0, "fold", folds)
        oof.insert(0, "id", frame.id)
        path = ROOT / "oof_predictions" / f"{name}.csv"
        oof.to_csv(path, index=False)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "class_order": MODEL_LABELS,
                    "config": cfg,
                    "fit_seconds": fit,
                    "inference_seconds": infer,
                    "artifact_sizes": sizes,
                    "loss_history": histories,
                },
                indent=2,
            )
        )
