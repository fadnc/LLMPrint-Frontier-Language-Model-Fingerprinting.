"""Fit and manifest the V3 topic-residual head in the pinned Kaggle sklearn slot."""

import json
import shutil
import subprocess
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from llmprint.features.v2 import neighborhood
from llmprint.inference.augment_v3 import residual
from llmprint.inference.context import topic_vectorizer
from llmprint.training.v2 import load_data

ROOT = Path("artifacts/v3/release")
CONFIG = Path("configs/kaggle/v3_topic_residual.json")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    settings = json.loads(CONFIG.read_text())
    current = version("scikit-learn")
    if current not in {"1.6.1", "1.7.1"}:
        raise RuntimeError(f"Unverified scikit-learn version {current}")
    data, _ = load_data()
    with np.load(settings["embedding_file"]) as stored:
        if not np.array_equal(stored["ids"], data.id):
            raise ValueError("Cached LUSR rows differ from official input IDs")
        vectors = stored["vectors"]
    with threadpool_limits(limits=settings["threads"]):
        topic = topic_vectorizer().fit(data.text)
        graph = neighborhood(topic.transform(data.text))
        centered = residual(vectors, graph, settings["residual_strength"])
        head = make_pipeline(
            StandardScaler(), LogisticRegression(C=settings["ridge_c"], max_iter=1500)
        ).fit(np.column_stack((vectors, centered)), data.model)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"head-{current}.joblib"
    joblib.dump({"topic": topic, "head": head}, path, compress=3)
    augment = ROOT / "augment_v3.py"
    shutil.copyfile("src/llmprint/inference/augment_v3.py", augment)
    manifest_path = ROOT / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.is_file()
        else {"release": "llmprint-v3-topic-residual-r1", "models": {}}
    )
    manifest.update(
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        inference_settings={
            key: settings[key] for key in ("residual_strength", "new_head_weight")
        },
        source_sha256=digest(augment),
        evaluation="reports/v3/topic_residual_metrics.csv",
    )
    manifest["models"][current] = {
        "file": path.name,
        "sha256": digest(path),
        "dependencies": {
            key: version(key) for key in ("numpy", "scipy", "joblib", "scikit-learn")
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"{manifest['release']} | sklearn {current} | {digest(manifest_path)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
