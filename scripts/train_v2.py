"""Train the requested V2 model families."""

import argparse
from pathlib import Path

from llmprint.training.v2 import CONFIG, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run(args.models, args.config)
