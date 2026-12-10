"""Benchmark the exact V4 release on varied official texts without labels."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=["cpu", "gpu"])
parser.add_argument(
    "--full-size",
    action="store_true",
    help="Also use the 4,000- and 6,000-row rehearsal path on CPU",
)
args = parser.parse_args()
full_size = args.device == "gpu" or args.full_size
report_name = (
    f"{args.device}_scalability" if args.device == "cpu" and full_size else args.device
)
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import psutil

ROOT = Path("artifacts/v4")
BASE = Path("artifacts/v2_2")
ROOTS = {k: BASE / f"{k}_release" for k in ("lexical", "neural")}
sys.path.insert(0, str((ROOTS["lexical"] / "src").resolve()))

from llmprint.data.official import read_passages
from llmprint.inference.deploy_v22 import Deployment, write_predictions
from llmprint.inference.runtime_v22 import Profile

release = ROOT / "release"
manifest = json.loads((release / "manifest.json").read_text())
claude_root = Path("artifacts/v3_1a/release")
claude_manifest = json.loads((claude_root / "manifest.json").read_text())
slot = version("scikit-learn")
head = joblib.load(release / manifest["models"][slot]["file"])
claude = joblib.load(claude_root / claude_manifest["models"][slot]["file"])
manifest.update(
    claude_classes=claude_manifest["claude_classes"], claude_mix=claude_manifest["mix"]
)
revision = json.loads((ROOTS["lexical"] / "manifest.json").read_text())["git_commit"]
spec = importlib.util.spec_from_file_location(
    "v4_production", release / "v4_production.py"
)
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)
if full_size:
    data = pd.read_csv("data/raw/train.csv", usecols=["text"], dtype=str)
    order = np.random.default_rng(42).permutation(len(data))
    batches = [
        pd.DataFrame(
            {
                "id": [f"rehearsal-{i:06d}" for i in range(size)],
                "text": data.text.iloc[np.resize(order, size)].tolist(),
            }
        )
        for size in (4000, 6000)
    ]
else:
    batches = [read_passages(Path("data/raw/test.csv"))]

reports = ROOT / "benchmarks"
reports.mkdir(parents=True, exist_ok=True)
records = []
for batch in batches:
    profile = Profile(reports / f"{report_name}_stages.csv", rows=len(batch))
    start = perf_counter()
    deploy = Deployment(ROOTS, "B", revision, profile)
    probability = v4.predict(
        deploy, batch.text.tolist(), release / "luar", head, claude, manifest, profile
    )
    file = reports / f"{args.device}_{len(batch)}.parquet"
    write_predictions(batch, probability, file, profile)
    timings = {
        "device": args.device,
        "rows": len(batch),
        "runtime_seconds": perf_counter() - start,
        "peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
        "peak_allocated_vram_bytes": profile.torch.cuda.max_memory_allocated()
        if profile.cuda
        else 0,
        "valid_rows": len(probability),
    }
    if not full_size:
        reversed_probs = v4.predict(
            deploy,
            batch.text.tolist()[::-1],
            release / "luar",
            head,
            claude,
            manifest,
            profile,
        )[::-1]
        single = np.vstack(
            [
                v4.predict(
                    deploy, [text], release / "luar", head, claude, manifest, profile
                )
                for text in batch.text
            ]
        )
        delta = max(
            np.max(abs(probability - reversed_probs)), np.max(abs(probability - single))
        )
        timings["invariance_max_absolute_probability_delta"] = float(delta)
        np.testing.assert_array_equal(probability.argmax(1), single.argmax(1))
        np.testing.assert_allclose(probability, single, atol=1e-4)
    records.append(timings)
    print(json.dumps(timings), flush=True)
    pd.DataFrame(records).to_csv(
        f"reports/v4/production_{report_name}_benchmark.csv", index=False
    )
