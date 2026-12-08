"""Prompt-grouped training, resumable OOF artifacts, and final fitting."""

import csv
import json
import os
import subprocess
import traceback
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.inference.smoke import aligned_probabilities
from llmprint.models.classical.smoke import build

OOF = Path("artifacts/oof_predictions")
CHECKPOINTS = Path("artifacts/checkpoints")
REGISTRY = Path("experiments/registry.csv")


def latest_commit() -> str:
    """Identify the source commit for the registry."""
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unavailable"


def register(row: dict) -> None:
    """Append an experiment event without modifying prior entries."""
    with REGISTRY.open(encoding="utf-8", newline="") as stream:
        fields = next(csv.reader(stream))
    with REGISTRY.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fields).writerow(row)


def run(config_path: Path) -> None:
    """Fit every configured model in five grouped folds and record failures."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    path = Path(config["data_dir"]) / "train.csv"
    seed, threads = config["seed"], config["threads"]
    frame = read_passages(path, training=True)
    folds = grouped_folds(frame, seed)
    texts, labels, groups = (
        frame[col].to_numpy() for col in ("text", "model", "prompt_id")
    )
    code = Path(__file__).parents[1]
    fingerprint = sha256(
        path.read_bytes()
        + config_path.read_bytes()
        + b"".join(
            source.read_bytes()
            for source in sorted(code.rglob("*.py"))
            if source.name != "__init__.py"
        )
    ).hexdigest()[:12]
    for directory in (OOF, CHECKPOINTS):
        directory.mkdir(parents=True, exist_ok=True)
    source_commit = latest_commit()
    for name in config["models"]:
        run_id = f"{name}-{fingerprint}"
        artifact = OOF / f"{run_id}.csv"
        metadata = artifact.with_suffix(".json")
        if artifact.exists() and metadata.exists():
            print(f"{run_id} already complete", flush=True)
            continue
        entry = {
            "experiment_id": run_id,
            "date": datetime.now(UTC).isoformat(),
            "model_name": name,
            "feature_set": name,
            "config_path": config_path.as_posix(),
            "seed": seed,
            "n_folds": 5,
            "artifact_path": artifact.as_posix(),
            "git_commit": source_commit,
        }
        probs = np.full((len(frame), len(MODEL_LABELS)), np.nan)
        predictions = np.empty(len(frame), dtype=object)
        scores, train_times, inference_times, sizes = [], [], [], []
        print(f"Running {run_id}", flush=True)
        try:
            with threadpool_limits(limits=threads):
                for fold in range(5):
                    train, valid = folds != fold, folds == fold
                    checkpoint = CHECKPOINTS / f"{run_id}-fold{fold}.joblib"
                    if checkpoint.exists():
                        saved = joblib.load(checkpoint)
                        model, fit_time = saved["estimator"], saved["fit_time"]
                    else:
                        model = build(
                            name, seed + fold, threads, labels[train], groups[train]
                        )
                        start = perf_counter()
                        model.fit(texts[train], labels[train])
                        fit_time = perf_counter() - start
                        temp = checkpoint.with_suffix(".tmp")
                        joblib.dump(
                            {"estimator": model, "fit_time": fit_time}, temp, compress=1
                        )
                        os.replace(temp, checkpoint)
                    start = perf_counter()
                    probs[valid] = aligned_probabilities(model, texts[valid])
                    if name == "uniform":
                        predictions[valid] = model.predict(texts[valid])
                    else:
                        predictions[valid] = np.asarray(MODEL_LABELS)[
                            probs[valid].argmax(axis=1)
                        ]
                    inference_times.append(perf_counter() - start)
                    scores.append(
                        balanced_accuracy_score(labels[valid], predictions[valid])
                    )
                    train_times.append(fit_time)
                    sizes.append(checkpoint.stat().st_size)
                    print(
                        f"{name} fold {fold}: {scores[-1]:.4f} ({fit_time:.1f}s)",
                        flush=True,
                    )
            if not np.isfinite(probs).all():
                raise ValueError("Incomplete OOF probability matrix")
            oof = pd.DataFrame(probs, columns=MODEL_LABELS)
            oof.insert(0, "prediction", predictions)
            oof.insert(0, "fold", folds)
            oof.insert(0, "id", frame.id)
            oof.to_csv(artifact, index=False)
            details = {
                "feature_set": name,
                "config": config,
                "fingerprint": fingerprint,
                "git_commit": source_commit,
                "fold_scores": scores,
                "fit_seconds": train_times,
                "inference_seconds": inference_times,
                "artifact_sizes": sizes,
                "class_order": MODEL_LABELS,
                "checksums": {"train.csv": sha256(path.read_bytes()).hexdigest()},
            }
            metadata.write_text(json.dumps(details, indent=2), encoding="utf-8")
            entry.update(
                status="completed",
                balanced_accuracy_mean=np.mean(scores),
                balanced_accuracy_std=np.std(scores),
                training_time_seconds=sum(train_times),
                macro_f1=f1_score(labels, predictions, average="macro"),
            )
        except Exception as error:  # noqa: BLE001 - isolate independent configured trials
            entry.update(status="failed", notes=f"{type(error).__name__}: {error}")
            traceback.print_exc()
        register(entry)


def fit_final(names: list[str], config_path: Path, output: Path) -> None:
    """Refit selected models on official training and save their equal-weight bundle."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame = read_passages(Path(config["data_dir"]) / "train.csv", training=True)
    models = []
    with threadpool_limits(limits=config["threads"]):
        for name in names:
            model = build(
                name, config["seed"], config["threads"], frame.model, frame.prompt_id
            )
            model.fit(frame.text.to_numpy(), frame.model.to_numpy())
            models.append((model, 1 / len(names)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    joblib.dump(
        {"labels": MODEL_LABELS, "models": models, "names": names},
        temporary,
        compress=3,
    )
    os.replace(temporary, output)
