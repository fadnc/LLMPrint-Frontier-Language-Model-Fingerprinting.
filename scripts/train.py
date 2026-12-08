"""Train grouped smoke experiments or refit selected models on all training data."""

import argparse
from pathlib import Path

from llmprint.training.smoke import fit_final, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/smoke_fast.yaml")
    )
    parser.add_argument("--final", nargs="+")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/checkpoints/smoke_final.joblib")
    )
    args = parser.parse_args()
    if args.final:
        fit_final(args.final, args.config, args.output)
    else:
        run(args.config)
