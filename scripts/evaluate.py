"""Evaluate smoke OOF predictions and write reproducible diagnostics."""

from llmprint.evaluation.smoke import evaluate

if __name__ == "__main__":
    print(evaluate().to_string(index=False))
