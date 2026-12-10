"""Measure how reranking behaves when topic neighborhoods become noisier."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.inference.deploy_v22 import geometric
from llmprint.training.v2 import load_data

SOURCE = Path("artifacts/v2/oof_predictions")
REPORT = Path("reports/v3")


def perturb(graph, rng, fraction):
    """Replace a fraction of weighted neighbors with random unlabeled rows."""
    graph = graph.tocoo()
    replacements = rng.random(graph.nnz) < fraction
    cols = graph.col.copy()
    # Random offset ensures a replacement never creates a self-loop.
    cols[replacements] = (
        graph.row[replacements] + rng.integers(1, graph.shape[0], replacements.sum())
    ) % graph.shape[0]
    return coo_matrix((graph.data, (graph.row, cols)), shape=graph.shape).tocsr()


def run():
    frame, folds = load_data()
    labels = np.asarray(MODEL_LABELS)
    members = [
        read_oof(SOURCE / f"{name}.csv", frame, folds)[0]
        for name in ("fused-6af5c19692da", "lexical", "lusr", "contrastive")
    ]
    controls = {"B": geometric(members[:3]), "C": geometric(members)}
    rows = []
    rng = np.random.default_rng(42)
    with threadpool_limits(limits=4):
        for fold in range(5):
            valid = folds == fold
            vectorizer = topic_vectorizer().fit(frame.text[~valid])
            matrix = vectorizer.transform(frame.text[valid])
            graph = neighborhood(matrix)
            prompt = frame.prompt_id[valid].to_numpy()
            truth = frame.model[valid]
            scenarios = {"original": graph}
            for portion in (0.25, 0.50, 0.75):
                for repeat in range(10):
                    scenarios[f"random_{portion:g}_{repeat}"] = perturb(
                        graph, rng, portion
                    )
            # Shrink rows with weak nearest-neighbor cosine using text alone.
            strength = np.zeros(graph.shape[0])
            for start in range(0, matrix.shape[0], 128):
                block = (matrix[start : start + 128] @ matrix.T).toarray()
                block[np.arange(len(block)), start + np.arange(len(block))] = 0
                strength[start : start + len(block)] = block.max(axis=1)
            scenarios["cosine_shrink"] = (
                diags(np.clip((strength - 0.12) / 0.25, 0, 1)) @ graph
            )
            for scenario, candidate in scenarios.items():
                edges = candidate.tocoo()
                mass = edges.data.sum()
                same = edges.data[prompt[edges.row] == prompt[edges.col]].sum()
                for name, baseline in controls.items():
                    p = baseline[valid]
                    independent = balanced_accuracy_score(truth, labels[p.argmax(1)])
                    output = rerank(p, candidate, strength=3)
                    post = balanced_accuracy_score(truth, labels[output.argmax(1)])
                    rows.append(
                        {
                            "fold": fold,
                            "anchor": name,
                            "scenario": scenario,
                            "weighted_same_prompt_share": float(same / mass),
                            "balanced_accuracy": post,
                            "delta_vs_independent": post - independent,
                        }
                    )
    detail = pd.DataFrame(rows)
    detail["scenario_group"] = detail.scenario.str.replace(r"_(\d+)$", "", regex=True)
    detail.to_csv(REPORT / "rerank_stress.csv", index=False)
    summary = detail.groupby(["anchor", "scenario_group"])[
        ["weighted_same_prompt_share", "balanced_accuracy", "delta_vs_independent"]
    ].mean()
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    run()
