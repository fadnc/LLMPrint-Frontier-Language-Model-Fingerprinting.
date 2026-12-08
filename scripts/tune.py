"""Nested prompt-grouped confirmation of word TF-IDF regularization selection."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.inference.smoke import aligned_probabilities
from llmprint.models.classical.smoke import logistic, word_vector


def run(path: Path) -> None:
    """Fit the vocabulary once per inner fold and choose C using only its training side."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    seed, candidates = config["seed"], config["word_c"]
    frame = read_passages(Path(config["data_dir"]) / "train.csv", training=True)
    texts, labels, groups = (
        frame[col].to_numpy() for col in ("text", "model", "prompt_id")
    )
    folds = grouped_folds(frame, seed)
    names = np.asarray(MODEL_LABELS)
    matrix = np.full((len(frame), len(names)), np.nan)
    trials, confirmation = [], []
    start = perf_counter()
    with threadpool_limits(limits=config["threads"]):
        for outer in range(5):
            outer_train, outer_valid = folds != outer, folds == outer
            x, y, g = texts[outer_train], labels[outer_train], groups[outer_train]
            splitter = StratifiedGroupKFold(3, shuffle=True, random_state=seed + outer)
            outer_trials = []
            for inner, (train, valid) in enumerate(splitter.split(x, y, g)):
                if set(g[train]) & set(g[valid]):
                    raise ValueError("Nested prompt leakage")
                vectorizer = word_vector()
                train_matrix = vectorizer.fit_transform(x[train])
                valid_matrix = vectorizer.transform(x[valid])
                for c in candidates:
                    model = logistic(c).fit(train_matrix, y[train])
                    score = balanced_accuracy_score(
                        y[valid], model.predict(valid_matrix)
                    )
                    outer_trials.append((outer, inner, c, score))
            trials.extend(outer_trials)
            scores = pd.DataFrame(
                outer_trials, columns=["outer", "inner", "c", "score"]
            )
            selected = float(scores.groupby("c").score.mean().idxmax())
            estimator = make_pipeline(word_vector(), logistic(selected)).fit(x, y)
            matrix[outer_valid] = aligned_probabilities(estimator, texts[outer_valid])
            predictions = names[matrix[outer_valid].argmax(axis=1)]
            score = balanced_accuracy_score(labels[outer_valid], predictions)
            confirmation.append((outer, selected, score))
            print(
                f"Outer fold {outer}: C={selected:g}, balanced accuracy={score:.4f}",
                flush=True,
            )
    if not np.isfinite(matrix).all():
        raise ValueError("Incomplete nested OOF predictions")
    predictions = names[matrix.argmax(axis=1)]
    pd.DataFrame(
        trials, columns=["outer_fold", "inner_fold", "c", "balanced_accuracy"]
    ).to_csv(
        "reports/tables/nested_word_trials.csv",
        index=False,
    )
    pd.DataFrame(
        confirmation, columns=["outer_fold", "selected_c", "balanced_accuracy"]
    ).to_csv(
        "reports/tables/nested_word_confirmation.csv",
        index=False,
    )
    pd.DataFrame(matrix, columns=MODEL_LABELS).assign(
        id=frame.id,
        fold=folds,
        prediction=predictions,
    )[["id", "fold", "prediction", *MODEL_LABELS]].to_csv(
        "artifacts/oof_predictions/nested_word.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "balanced_accuracy": balanced_accuracy_score(labels, predictions),
                "macro_f1": f1_score(labels, predictions, average="macro"),
                "training_seconds": perf_counter() - start,
            }
        ]
    ).to_csv("reports/tables/nested_word_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/smoke_tuning.yaml")
    )
    run(parser.parse_args().config)
