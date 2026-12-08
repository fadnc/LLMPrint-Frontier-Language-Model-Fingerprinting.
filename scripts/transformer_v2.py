"""Execute the local low-VRAM transformer pilot."""

import argparse
from pathlib import Path

from llmprint.models.transformers.v2 import pilot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/v2/embeddings/lusr")
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--outer", type=int, default=0)
    args = parser.parse_args()
    print(pilot(args.checkpoint, args.epochs, args.outer))
