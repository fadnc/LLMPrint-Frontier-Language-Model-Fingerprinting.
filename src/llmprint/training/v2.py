"""Resumable five-fold experiment runner for V2."""

import json
import os
import traceback
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.inference.smoke import aligned_probabilities
from llmprint.models.classical.v2 import build

ROOT = Path("artifacts/v2")
REPORTS = Path("reports/v2")
CONFIG = Path("configs/experiments/v2/local_cpu.yaml")


def load_data():
    """Read original data and check exact historic fold identity."""
    frame = read_passages(Path("data/raw/train.csv"), training=True)
    folds = grouped_folds(frame)
    path = Path("data/splits/grouped_folds.csv")
    if path.is_file():
        reference = pd.read_csv(path, dtype={"id": str}).set_index("id")
        if not np.array_equal(reference.loc[frame.id, "fold"], folds):
            raise ValueError("Historic V1 folds differ from V2 assignment")
    return frame, folds


def external_rows(external, training_size, name, config, seed):
    """Select only globally screened, explicitly eligible external examples."""
    if not external.eligibility_status.eq("external_verified").all():
        raise ValueError("Unverified external rows cannot enter training")
    if (
        "related_to_official_risk" in external
        and external.related_to_official_risk.any()
    ):
        raise ValueError("External ancestry overlaps official prompts")
    if name == "external_all":
        return external
    groups = external[external.quality_ok].groupby("model", sort=True)
    ratio_index = 0 if name == "external_balanced" else 1
    cap = int(training_size * config["external_ratios"][ratio_index] / groups.ngroups)
    if not cap:
        raise ValueError("No external training rows available")
    pieces = [
        group.sample(n=min(len(group), cap), random_state=seed) for _, group in groups
    ]
    return pd.concat(pieces, ignore_index=True)


def fit(model, name, x, y, external, cfg, seed):
    """Fit an official-only or explicitly weighted external-data candidate."""
    if not name.startswith("external_"):
        return model.fit(x, y)
    pool = external_rows(external, len(y), name, cfg, seed)
    if not set(pool.model).issubset(MODEL_LABELS):
        raise ValueError("External class outside the official taxonomy")
    weight = cfg["official_weight"] if name == "external_weighted" else 1.0
    return model.fit(
        np.r_[x, pool.text.to_numpy()],
        np.r_[y, pool.model.to_numpy()],
        catboostclassifier__sample_weight=np.r_[
            np.full(len(y), weight), np.ones(len(pool))
        ],
    )


def run(names: list[str], config_path: Path = CONFIG) -> None:
    """Fit and evaluate independently resumable prompt-disjoint folds."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame, folds = load_data()
    oof, models = ROOT / "oof_predictions", ROOT / "checkpoints"
    for directory in (oof, models, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
    code = [
        Path(__file__),
        Path("src/llmprint/models/classical/v2.py"),
        Path("src/llmprint/features/v2.py"),
    ]
    fingerprint = sha256(
        config_path.read_bytes()
        + Path("data/raw/train.csv").read_bytes()
        + b"".join(p.read_bytes() for p in code)
    ).hexdigest()[:12]
    for name in names:
        try:
            texts = frame.text.to_numpy()
            labels = frame.model.to_numpy()
            external = None
            if name.startswith("external_"):
                external_path = Path("data/processed/v2/external_verified.parquet")
                external = pd.read_parquet(external_path)
                signature = sha256(external_path.read_bytes()).hexdigest()[:8]
            elif name == "lusr":
                path = ROOT / "embeddings/official_lusr.npz"
                with np.load(path) as cached:
                    if not np.array_equal(cached["ids"], frame.id):
                        raise ValueError("LUSR vector cache IDs differ")
                    texts = cached["vectors"]
                signature = sha256(texts.tobytes()).hexdigest()[:8]
            else:
                signature = "official"
            run_id = f"{name}-{fingerprint}-{signature}"
            metadata = oof / f"{name}.json"
            artifact = oof / f"{name}.csv"
            if (
                artifact.is_file()
                and metadata.is_file()
                and json.loads(metadata.read_text(encoding="utf-8")).get("run_id")
                == run_id
            ):
                continue
            probs = np.full((len(frame), len(MODEL_LABELS)), np.nan)
            times, inference, sizes = [], [], []
            with threadpool_limits(limits=cfg["threads"]):
                for fold in range(5):
                    train, valid = folds != fold, folds == fold
                    checkpoint = models / f"{run_id}-fold{fold}.joblib"
                    if checkpoint.is_file():
                        saved = joblib.load(checkpoint)
                        estimator, elapsed = saved["model"], saved["fit_seconds"]
                    else:
                        estimator = build(name, cfg, cfg["seed"] + fold)
                        start = perf_counter()
                        fit(
                            estimator,
                            name,
                            texts[train],
                            labels[train],
                            external,
                            cfg,
                            cfg["seed"] + fold,
                        )
                        elapsed = perf_counter() - start
                        temporary = checkpoint.with_suffix(".tmp")
                        joblib.dump(
                            {"model": estimator, "fit_seconds": elapsed},
                            temporary,
                            compress=1,
                        )
                        os.replace(temporary, checkpoint)
                    start = perf_counter()
                    probs[valid] = aligned_probabilities(estimator, texts[valid])
                    inference.append(perf_counter() - start)
                    times.append(elapsed)
                    sizes.append(checkpoint.stat().st_size)
                    predicted = np.asarray(MODEL_LABELS)[probs[valid].argmax(axis=1)]
                    score = balanced_accuracy_score(labels[valid], predicted)
                    print(
                        f"{name} fold {fold} balanced accuracy {score:.4f} | {elapsed:.1f}s",
                        flush=True,
                    )
            if not np.isfinite(probs).all():
                raise ValueError("Incomplete OOF probabilities")
            predictions = np.asarray(MODEL_LABELS)[probs.argmax(axis=1)]
            rows = pd.DataFrame(probs, columns=MODEL_LABELS)
            rows.insert(0, "prediction", predictions)
            rows.insert(0, "fold", folds)
            rows.insert(0, "id", frame.id)
            rows.to_csv(artifact, index=False)
            metadata.write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "class_order": MODEL_LABELS,
                        "config": cfg,
                        "fit_seconds": times,
                        "inference_seconds": inference,
                        "artifact_sizes": sizes,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as error:  # noqa: BLE001 - isolate independent research trials
            traceback.print_exc()
            with (REPORTS / "failures.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"model": name, "error": repr(error)}) + "\n")
