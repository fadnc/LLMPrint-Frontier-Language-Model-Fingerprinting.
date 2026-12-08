"""Generate and validate submission.parquet."""

import argparse
from pathlib import Path

from llmprint.inference.smoke import submit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/checkpoints/smoke_final.joblib"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/submissions/submission.parquet")
    )
    args = parser.parse_args()
    print(f"Validated {len(submit(args.test, args.artifact, args.output))} predictions")
