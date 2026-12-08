"""Predict the author of a passage with the selected smoke model."""

import argparse
from pathlib import Path

from llmprint.inference.smoke import Predictor

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/checkpoints/smoke_final.joblib"),
    )
    args = parser.parse_args()
    print(Predictor(args.artifact).predict(args.text))
