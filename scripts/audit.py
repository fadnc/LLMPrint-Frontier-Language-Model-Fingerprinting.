"""Run the official data audit."""

import argparse
from pathlib import Path

from llmprint.data.official import audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    print(audit(parser.parse_args().data_dir))
