"""Compare fixed soft candidate penalties on held-out prompt batches."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.evaluation.v2 import CLASSES, aggregate
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.training.v2 import REPORTS, ROOT, load_data


def run() -> None:
    """Fit topic TF-IDF on each training fold and rerank held-out probabilities."""
    directory = ROOT / "oof_predictions"
    frame, folds = load_data()
    base_path = next(directory.glob("fused-*.csv"))
    arrays = {"fused": read_oof(base_path, frame, folds)[0]}
    for component in ("lusr", "lexical", "contextual", "contrastive"):
        path = directory / f"{component}.csv"
        if path.is_file() and path.with_suffix(".json").is_file():
            arrays[component] = read_oof(path, frame, folds)[0]
    components = [name for name in ("fused", "lusr", "contrastive") if name in arrays]
    extensions = [
        *components,
        *(name for name in ("lexical", "contextual") if name in arrays),
    ]
    composition = {"combined_geometric": components, "combined_rank": components}
    if extensions != components:
        composition["extended_geometric"] = extensions
    if {"lexical", "lusr", "contrastive"}.issubset(arrays):
        composition["multiview_geometric"] = ["lexical", "lusr", "contrastive"]
    for name, members in composition.items():
        method = "rank" if name == "combined_rank" else "geometric"
        arrays[name] = aggregate([arrays[k] for k in members], method)
    # Rank scores are less sharp and need a power transform before competition.
    arrays["combined_rank"] **= 2
    arrays["combined_rank"] /= arrays["combined_rank"].sum(axis=1, keepdims=True)
    diagnostic = []
    candidates = [(name, strength) for name in arrays for strength in (1.2, 2.0, 3.0)]
    result = {key: np.empty_like(arrays[key[0]]) for key in candidates}
    fit_times, inference_times = [], []
    for fold in range(5):
        train, valid = folds != fold, folds == fold
        start = perf_counter()
        model = topic_vectorizer().fit(frame.text[train])
        fit_times.append(perf_counter() - start)
        start = perf_counter()
        graph = neighborhood(model.transform(frame.text[valid]))
        groups = frame.prompt_id[valid].to_numpy()
        rows, cols = graph.nonzero()
        diagnostic.append(
            {
                "fold": fold,
                "pairs": len(rows),
                "precision": np.mean(groups[rows] == groups[cols]),
                "weighted_same_prompt_share": float(
                    graph.multiply(groups[:, None] == groups).sum() / graph.sum()
                ),
            }
        )
        for name, strength in candidates:
            result[name, strength][valid] = rerank(arrays[name][valid], graph, strength)
        inference_times.append(perf_counter() - start)
    pd.DataFrame(diagnostic).to_csv(REPORTS / "neighbor_diagnostics.csv", index=False)
    for (name, strength), p in result.items():
        output = pd.DataFrame(p, columns=MODEL_LABELS)
        output.insert(0, "prediction", CLASSES[p.argmax(axis=1)])
        output.insert(0, "fold", folds)
        output.insert(0, "id", frame.id)
        suffix = "" if strength == 1.2 else f"_strength{int(strength)}"
        path = directory / f"rerank_{name}{suffix}.csv"
        output.to_csv(path, index=False)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "fit_seconds": fit_times,
                    "inference_seconds": inference_times,
                    "strength": strength,
                    "components": composition.get(name, [name]),
                    "method": "geometric" if name.endswith("_geometric") else "rank",
                    "rank_power": 2 if name == "combined_rank" else 1,
                },
                indent=2,
            )
        )
    print(pd.DataFrame(diagnostic).to_string(index=False))


if __name__ == "__main__":
    run()
