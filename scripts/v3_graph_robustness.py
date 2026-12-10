"""Compare clean and noise-augmented V3 heads on prompt-disjoint stress folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v3_rerank_stress import perturb
from v3_topic_residual import CONFIG, OUTPUT, REPORT, paired_interval

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.features.v2 import neighborhood
from llmprint.inference.augment_v3 import residual, weighted_geometric
from llmprint.inference.context import topic_vectorizer
from llmprint.inference.smoke import aligned_probabilities


def design(vectors, graph, amount):
    return np.column_stack((vectors, residual(vectors, graph, amount)))


def run():
    settings = json.loads(CONFIG.read_text())
    config = json.loads(Path("configs/kaggle/v3_graph_robustness.json").read_text())
    from llmprint.training.v2 import load_data

    frame, folds = load_data()
    with np.load(settings["embedding_file"]) as cached:
        np.testing.assert_array_equal(cached["ids"], frame.id)
        embeddings = cached["vectors"]
    base = read_oof(OUTPUT / "b_control.csv", frame, folds)[0]
    known = read_oof(OUTPUT / "b_with_combined.csv", frame, folds)[0]
    labels = np.asarray(MODEL_LABELS)
    strength = settings["residual_strength"]
    draws = config["validation_corruptions"]
    rng = np.random.default_rng(config["seed"])
    result = {
        (method, corruption): np.full_like(base, np.nan)
        for method in ("clean", "noise_augmented")
        for corruption in draws
    }
    with threadpool_limits(limits=settings["threads"]):
        for fold in range(5):
            valid = folds == fold
            train_text = frame.text[~valid]
            topic = topic_vectorizer().fit(train_text)
            train_graph = neighborhood(topic.transform(train_text))
            valid_graph = neighborhood(topic.transform(frame.text[valid]))
            clean_x = design(embeddings[~valid], train_graph, strength)
            noise_x = design(
                embeddings[~valid],
                perturb(train_graph, rng, config["train_corruption"]),
                strength,
            )
            by_corruption = {
                c: design(
                    embeddings[valid],
                    perturb(valid_graph, rng, c) if c else valid_graph,
                    strength,
                )
                for c in draws
            }
            y = frame.model[~valid].to_numpy()
            for name, data, truth, weights in (
                ("clean", clean_x, y, np.ones(len(y))),
                (
                    "noise_augmented",
                    np.vstack((clean_x, noise_x)),
                    np.tile(y, 2),
                    np.full(2 * len(y), 0.5),
                ),
            ):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=settings["ridge_c"], max_iter=1500),
                )
                model.fit(data, truth, logisticregression__sample_weight=weights)
                for c, x in by_corruption.items():
                    pred = aligned_probabilities(model, x)
                    result[name, c][valid] = weighted_geometric(
                        base[valid], pred, settings["new_head_weight"]
                    )
            print(f"Graph robustness fold {fold} complete", flush=True)
    np.testing.assert_allclose(result["clean", 0.0], known, rtol=1e-8, atol=1e-10)
    rows = []
    for (method, c), probs in result.items():
        pred = labels[probs.argmax(1)]
        confidence = (
            paired_interval(frame, result["clean", c], probs)
            if method == "noise_augmented"
            else [0.0, 0.0]
        )
        rows.append(
            {
                "method": method,
                "neighbor_corruption": c,
                "balanced_accuracy": balanced_accuracy_score(frame.model, pred),
                "macro_f1": f1_score(frame.model, pred, average="macro"),
                "delta_vs_clean_training_lower_95": confidence[0],
                "delta_vs_clean_training_upper_95": confidence[1],
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORT / "graph_robustness.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
