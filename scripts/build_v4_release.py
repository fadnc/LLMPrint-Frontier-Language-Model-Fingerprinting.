"""Fit the qualified V4 independent LUAR head and pin the release payload."""

import json
import shutil
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from llmprint.training.v2 import load_data
from llmprint.v4.replay import sha256

ROOT = Path("artifacts/v4")
RELEASE = ROOT / "release"
REPORT = Path("reports/v4")
CANDIDATE = "B_plus_LUAR_and_Claude"


def qualified():
    """Require measured improvement and the predeclared held-topic tolerance."""
    ranking = pd.read_csv(REPORT / "candidate_ranking.csv").set_index("candidate")
    topic = pd.read_csv(REPORT / "topic_candidate_comparison.csv").set_index(
        "candidate"
    )
    if not bool(ranking.at[CANDIDATE, "passes_measured_gates"]):
        raise RuntimeError("Candidate failed the original and stress gates")
    delta = (
        topic.at[CANDIDATE, "balanced_accuracy"] - topic.at["B", "balanced_accuracy"]
    )
    if delta < -0.01:
        raise RuntimeError("Candidate failed the held-topic tolerance")
    return delta


def main():
    delta = qualified()
    current = version("scikit-learn")
    if current not in {"1.6.1", "1.7.1"}:
        raise RuntimeError(f"Unsupported serialized model version: {current}")
    frame, _ = load_data()
    with np.load(ROOT / "embeddings/luar.npz") as cached:
        np.testing.assert_array_equal(cached["ids"], frame.id)
        vectors = cached["vectors"]
        recipe = json.loads(cached["recipe"].item())
    checkpoint = ROOT / "encoders/luar"
    if sha256(checkpoint / "model.safetensors") != recipe["weights"]:
        raise ValueError("LUAR checkpoint differs from the evaluated cache")
    with threadpool_limits(limits=2):
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
        )
        model.fit(vectors, frame.model)
    RELEASE.mkdir(parents=True, exist_ok=True)
    destination = RELEASE / "luar"
    destination.mkdir(exist_ok=True)
    names = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "README.md",
    )
    for name in names:
        target = destination / name
        if not target.is_file() or sha256(target) != sha256(checkpoint / name):
            shutil.copyfile(checkpoint / name, target)
    source = RELEASE / "v4_production.py"
    shutil.copyfile("src/llmprint/v4/production.py", source)
    artifact = RELEASE / f"head-{current}.joblib"
    joblib.dump(model, artifact, compress=3)
    path = RELEASE / "manifest.json"
    previous = json.loads(path.read_text()) if path.is_file() else {"models": {}}
    previous.update(
        {
            "release": "llmprint-v4-independent-r1",
            "candidate": CANDIDATE,
            "held_topic_delta": delta,
            "luar_revision": recipe["revision"],
            "luar_weight": 0.20,
            "files": {
                "v4_production.py": sha256(source),
                **{f"luar/{name}": sha256(destination / name) for name in names},
            },
        }
    )
    previous["models"][current] = {
        "file": artifact.name,
        "sha256": sha256(artifact),
        "dependencies": {
            name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")
        },
    }
    path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    print(f"V4 {current} manifest: {sha256(path)}", flush=True)


if __name__ == "__main__":
    main()
