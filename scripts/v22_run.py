"""Run a production or diagnostic V2.2 entrypoint using explicit paths."""

import argparse
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("artifacts/v2_2"))
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--variant", choices="ABCD", default="D")
parser.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
parser.add_argument("--sizes", type=int, nargs="+")
parser.add_argument("--tag", default="scalability")
parser.add_argument("--data", type=Path, default=Path("data/raw"))
args = parser.parse_args()
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = str(args.threads)
for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

roots = {name: args.root / f"{name}_release" for name in ("lexical", "neural", "full")}
revision = json.loads((roots["lexical"] / "manifest.json").read_text())["git_commit"]
sys.path.insert(0, str((roots["lexical"] / "src").resolve()))
if args.sizes:
    from llmprint.inference.diagnose_v22 import rehearsal

    rehearsal(
        roots,
        revision,
        args.data / "train.csv",
        args.output,
        args.threads,
        args.sizes,
        args.variant,
        args.tag,
    )
else:
    from llmprint.inference.deploy_v22 import production

    production(roots, args.variant, revision, args.data, args.output, args.threads)
