"""Test the exploratory LUAR/Claude average with fresh topic-held-out fits."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics
from v31a_claude_specialist import CLAUDE, SETTINGS, fit_specialist, select_pool

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data

ROOT = Path("artifacts/v4")
REPORT = Path("reports/v4")


def run():
    frame, _ = load_data()
    topic = (
        pd.read_csv(REPORT / "topic_assignments.csv")
        .set_index("prompt_id")
        .topic_cluster
    )
    folds = frame.prompt_id.map(topic).to_numpy()
    labels = np.asarray(MODEL_LABELS)
    y = pd.Index(labels).get_indexer(frame.model)
    b_path = ROOT / "predictions/b_topic_42.csv"
    while not (REPORT / "b_topic_42.csv").is_file():
        time.sleep(30)
    b = read_oof(b_path, frame, folds)[0]
    with np.load(ROOT / "embeddings/luar.npz") as saved:
        np.testing.assert_array_equal(saved["ids"], frame.id)
        vectors = saved["vectors"]
    settings = json.loads(SETTINGS.read_text())
    pool = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )
    outputs = {
        "B": b,
        "B_plus_luar": np.empty_like(b),
        "B_plus_Claude": np.empty_like(b),
    }
    with threadpool_limits(limits=2):
        for fold in range(5):
            valid = folds == fold
            train = ~valid
            if set(frame.prompt_id[train]) & set(frame.prompt_id[valid]):
                raise ValueError("Topic train and validation prompt overlap")
            probe = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
            )
            probe.fit(vectors[train], frame.model[train])
            outputs["B_plus_luar"][valid] = weighted_geometric(
                b[valid], aligned_probabilities(probe, vectors[valid]), 0.20
            )
            head = fit_specialist(
                frame[train & frame.model.isin(CLAUDE)], pool, settings
            )
            q = head.predict_proba(frame.text[valid])[
                :, pd.Index(head.classes_).get_indexer(CLAUDE)
            ]
            control = b[valid].copy()
            indices = pd.Index(labels).get_indexer(CLAUDE)
            scores = control[:, indices]
            weight = settings["specialist_mix"]
            control[:, indices] = (1 - weight) * scores + weight * q * scores.sum(
                1, keepdims=True
            )
            outputs["B_plus_Claude"][valid] = control
            print(f"Topic holdout candidate fold {fold} complete", flush=True)
    outputs["B_plus_LUAR_and_Claude"] = (
        outputs["B_plus_luar"] + outputs["B_plus_Claude"]
    ) / 2
    records = []
    for name, p in outputs.items():
        ci = interval(y, p.argmax(1), b.argmax(1), frame.prompt_id.to_numpy(), 1000)
        records.append(
            {
                "candidate": name,
                **metrics(y, p),
                "paired_delta_lower_95": ci[0],
                "paired_delta_upper_95": ci[1],
            }
        )
        out = pd.DataFrame(p, columns=labels)
        out.insert(0, "prediction", labels[p.argmax(1)])
        out.insert(0, "fold", folds)
        out.insert(0, "id", frame.id)
        out.to_csv(ROOT / f"predictions/topic_{name}_42.csv", index=False)
    result = pd.DataFrame(records)
    result.to_csv(REPORT / "topic_candidate_comparison.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
