"""Evaluate reproducible V2 OOF results."""

from llmprint.evaluation.v2 import summarize

if __name__ == "__main__":
    print(
        summarize()[
            ["model", "balanced_accuracy", "macro_f1", "fold_sd", "fit_seconds"]
        ].to_string(index=False)
    )
