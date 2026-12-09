"""Measure D prediction parity across the shipped CPU and CUDA inference paths."""

import argparse
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=("cpu", "cuda"))
args = parser.parse_args()
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

root = Path("artifacts/v2_2")
roots = {key: root / f"{key}_release" for key in ("lexical", "neural", "full")}
sys.path.insert(0, str((roots["lexical"] / "src").resolve()))

import numpy as np
import pandas as pd

from llmprint.inference.deploy_v22 import Deployment
from llmprint.inference.runtime_v22 import Profile

corpus = pd.read_csv("data/raw/train.csv", usecols=["text"], dtype=str)
texts = corpus.text.sample(n=120, random_state=42).tolist()
revision = json.loads((roots["lexical"] / "manifest.json").read_text())["git_commit"]
output = root / "kaggle_deploy" / "parity"
output.mkdir(parents=True, exist_ok=True)
profile = Profile(output / f"{args.device}.csv", rows=len(texts))
deploy = Deployment(roots, "D", revision, profile)
components = deploy.components(texts, profile)
assert deploy.encoder.cuda == (args.device == "cuda")
probabilities = deploy.combine(components, texts, "D", profile)
np.save(output / f"{args.device}.npy", probabilities)
