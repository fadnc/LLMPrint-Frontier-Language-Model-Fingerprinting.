"""Fit/load a V2 recipe and generate a validated offline submission."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import read_passages
from llmprint.evaluation.v2 import aggregate
from llmprint.features.lusr import encode
from llmprint.inference.context import apply_reranker, topic_vectorizer
from llmprint.inference.smoke import aligned_probabilities, validate_submission
from llmprint.models.classical.smoke import build as build_v1
from llmprint.models.classical.v2 import build
from llmprint.models.contrastive.v2 import StyleHead
from llmprint.training.v2 import fit

EMBEDDED = {"lusr", "frozen_mlp", "contrastive"}


def runtime(components: list[str]) -> dict[str, str]:
    """Version match all libraries whose types occur in the fitted bundle."""
    dependencies = ["scikit-learn", "numpy", "scipy", "joblib"]
    if any(
        c in {"dense", "contextual"} or c.startswith("external_") for c in components
    ):
        dependencies.append("catboost")
    return {name: version(name) for name in dependencies}


def fit_recipe(spec: dict, train_path: Path, directory: Path) -> dict:
    """Refit a portable recipe offline in the active library versions."""
    if sha256(train_path.read_bytes()).hexdigest() != spec["official_sha256"]:
        raise ValueError("Official training digest differs from the V2 recipe")
    frame = read_passages(train_path, training=True)
    text, labels, groups = (
        frame[col].to_numpy() for col in ("text", "model", "prompt_id")
    )
    components = spec["components"]
    cfg = spec["config"]
    vectors = None
    if EMBEDDED.intersection(components):
        with np.load(directory / "official_lusr.npz") as cache:
            if not np.array_equal(frame.id, cache["ids"]):
                raise ValueError("Embedding cache IDs differ from the recipe")
            vectors = cache["vectors"]
    models = {}
    with threadpool_limits(limits=cfg["threads"]):
        for name in components:
            if name == "fused":
                model = build_v1("fused", cfg["seed"], cfg["threads"]).fit(text, labels)
            elif name in {"frozen_mlp", "contrastive"}:
                model = StyleHead(
                    spec["contrastive_config"], cfg["seed"], name == "contrastive"
                )
                model.fit(vectors, labels, groups)
            else:
                estimator = build(name, cfg, cfg["seed"])
                external = (
                    pd.read_parquet(directory / "external_verified.parquet")
                    if name.startswith("external_")
                    else None
                )
                model = fit(
                    estimator,
                    name,
                    vectors if name == "lusr" else text,
                    labels,
                    external,
                    cfg,
                    cfg["seed"],
                )
            models[name] = model
        topic = topic_vectorizer().fit(text) if spec.get("rerank") else None
    return {"models": models, "topic": topic, "class_order": MODEL_LABELS}


def load_recipe(directory: Path, train_path: Path, force_refit: bool = False):
    """Use exact-version artifacts or rebuild before deserializing anything."""
    spec = json.loads((directory / "release_v2.json").read_text(encoding="utf-8"))
    path = directory / "v2_final.joblib"
    if (
        not force_refit
        and path.is_file()
        and runtime(spec["components"]) == spec["runtime"]
    ):
        bundle = joblib.load(path)
    else:
        print(
            "Fitting the published recipe with the active library versions.", flush=True
        )
        bundle = fit_recipe(spec, train_path, directory)
    if tuple(bundle["class_order"]) != MODEL_LABELS:
        raise ValueError("Bundle taxonomy does not match")
    return spec, bundle


def predict(spec: dict, bundle: dict, texts: list[str], directory: Path) -> np.ndarray:
    """Align probabilities and preserve full-batch context when configured."""
    if not texts:
        return np.empty((0, len(MODEL_LABELS)))
    arrays = []
    vectors = (
        encode(texts, directory / "lusr")
        if EMBEDDED.intersection(spec["components"])
        else None
    )
    with threadpool_limits(limits=spec["config"]["threads"]):
        for name in spec["components"]:
            estimator = bundle["models"][name]
            source = vectors if name in EMBEDDED else texts
            if name == "contextual":
                array = aligned_probabilities(estimator, source)
            else:
                array = np.vstack(
                    [
                        aligned_probabilities(estimator, source[i : i + 128])
                        for i in range(0, len(texts), 128)
                    ]
                )
            arrays.append(array)
    use_rank = spec.get("rank_power", 1) != 1
    probabilities = (
        arrays[0]
        if len(arrays) == 1 and not use_rank
        else aggregate(arrays, spec["method"])
    )
    power = spec.get("rank_power", 1)
    if power != 1:
        probabilities = probabilities**power
        probabilities /= probabilities.sum(axis=1, keepdims=True)
    if spec.get("rerank"):
        probabilities = apply_reranker(
            bundle["topic"], texts, probabilities, spec["strength"]
        )
    return probabilities


def write_submission(directory: Path, data_dir: Path, output: Path) -> pd.DataFrame:
    """Load a release recipe, predict and verify identical Parquet row IDs."""
    test = read_passages(data_dir / "test.csv")
    spec, bundle = load_recipe(directory, data_dir / "train.csv")
    print(f"Loaded offline recipe {spec['name']}", flush=True)
    start = perf_counter()
    matrix = predict(spec, bundle, test.text.tolist(), directory)
    labels = np.asarray(MODEL_LABELS)[matrix.argmax(axis=1)]
    result = pd.DataFrame({"id": test.id, "model": labels})
    validate_submission(result, test)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    validate_submission(pd.read_parquet(output), test)
    print(f"Validated {len(result)} predictions in {perf_counter() - start:.2f}s")
    return result
