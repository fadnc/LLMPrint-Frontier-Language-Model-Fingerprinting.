"""Compare row-independent OOF candidates on the same stress subsets as B."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix
from v4_checkpoint1 import interval, metrics, subsets

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.training.v2 import load_data

ROOT = Path("artifacts/v4/predictions")
REPORT = Path("reports/v4")


def run():
    frame, folds = load_data()
    config = yaml.safe_load(Path("configs/v4/evaluation.yaml").read_text())
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    groups = frame.prompt_id.to_numpy()
    b = read_oof(ROOT / "champion_b_oof.csv", frame, folds)[0]
    matrices = {"B": b}
    for path in sorted(ROOT.glob("B_plus_*.csv")):
        matrices[path.stem] = read_oof(path, frame, folds)[0]
    matrices["B_plus_Claude"] = read_oof(
        Path("artifacts/v3_1a/oof_predictions/b_control_external_specialist.csv"),
        frame,
        folds,
    )[0]
    if "B_plus_luar" in matrices:
        matrices["B_plus_LUAR_and_Claude"] = (
            matrices["B_plus_luar"] + matrices["B_plus_Claude"]
        ) / 2

    per_class = []
    confusion = []
    for name, probabilities in matrices.items():
        counts = confusion_matrix(
            y, probabilities.argmax(1), labels=np.arange(len(MODEL_LABELS))
        )
        for true_index, label in enumerate(MODEL_LABELS):
            support = int(counts[true_index].sum())
            per_class.append(
                {
                    "candidate": name,
                    "model": label,
                    "support": support,
                    "recall": counts[true_index, true_index] / support,
                }
            )
            for predicted_index, predicted in enumerate(MODEL_LABELS):
                confusion.append(
                    {
                        "candidate": name,
                        "true_model": label,
                        "predicted_model": predicted,
                        "count": counts[true_index, predicted_index],
                    }
                )
    pd.DataFrame(per_class).to_csv(
        REPORT / "candidate_per_class_metrics.csv", index=False
    )
    pd.DataFrame(confusion).to_csv(
        REPORT / "candidate_confusion_matrices.csv", index=False
    )

    cases = defaultdict(list)
    for fold in range(5):
        rows = np.flatnonzero(folds == fold)
        for environment, seed, batch in subsets(frame, rows, config):
            cases[environment, seed].append(batch)
    cases["original", 42].append(np.arange(len(frame)))
    words = frame.text.str.split().str.len()
    for low, high in zip(
        config["length_word_edges"][:-1], config["length_word_edges"][1:], strict=True
    ):
        cases[f"length_{low}_{high}", 42].append(
            np.flatnonzero((words >= low) & (words < high))
        )

    rows = []
    for (environment, seed), batches in cases.items():
        batch = np.concatenate(batches)
        reference = b[batch]
        measured = metrics(y[batch], reference)["balanced_accuracy"]
        for name, p in matrices.items():
            values = metrics(y[batch], p[batch])
            ci = interval(
                y[batch],
                p[batch].argmax(1),
                reference.argmax(1),
                groups[batch],
                config["bootstrap_draws"],
            )
            rows.append(
                {
                    "environment": environment,
                    "seed": seed,
                    "candidate": name,
                    "rows": len(batch),
                    "class_support": len(np.unique(y[batch])),
                    **values,
                    "balanced_accuracy_delta_vs_B": values["balanced_accuracy"]
                    - measured,
                    "paired_delta_lower_95": ci[0],
                    "paired_delta_upper_95": ci[1],
                }
            )
    detail = pd.DataFrame(rows)
    detail.to_csv(REPORT / "independent_candidate_robustness.csv", index=False)
    grouped = detail.groupby(["candidate", "environment"])[
        ["balanced_accuracy", "balanced_accuracy_delta_vs_B"]
    ].mean()
    ranking = grouped.groupby(level=0).agg(
        worst_balanced_accuracy=("balanced_accuracy", "min"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        environment_sd=("balanced_accuracy", "std"),
        worst_delta_vs_B=("balanced_accuracy_delta_vs_B", "min"),
    )
    ranking["original_delta_lower_95"] = (
        detail.loc[detail.environment.eq("original")]
        .set_index("candidate")
        .paired_delta_lower_95
    )
    ranking["passes_measured_gates"] = (
        (ranking.worst_delta_vs_B >= -0.01)
        & (ranking.original_delta_lower_95 > 0)
        & (ranking.mean_balanced_accuracy > ranking.at["B", "mean_balanced_accuracy"])
    )
    ranking.sort_values("worst_delta_vs_B", ascending=False).to_csv(
        REPORT / "candidate_ranking.csv"
    )
    print(ranking.round(4).to_string(), flush=True)


if __name__ == "__main__":
    run()
