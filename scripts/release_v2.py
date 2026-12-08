"""Build, stress-test, and package a selected V2 recipe."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import yaml

from llmprint.data.official import read_passages
from llmprint.inference.v2 import (
    EMBEDDED,
    fit_recipe,
    predict,
    runtime,
    write_submission,
)
from llmprint.training.v2 import CONFIG, REPORTS, ROOT


def release(name: str, benchmark_rows: int) -> None:
    """Package the named experiment and associated version-independent fallback recipe."""
    ensembles = json.loads((REPORTS / "ensembles.json").read_text())
    cfg = yaml.safe_load(CONFIG.read_text())
    contrastive = yaml.safe_load(
        Path("configs/experiments/v2/contrastive.yaml").read_text()
    )
    recipe = ensembles.get(name, {"components": [name], "method": "arithmetic"}).copy()
    if name.startswith("rerank_"):
        meta = json.loads((ROOT / "oof_predictions" / f"{name}.json").read_text())
        recipe.update(
            components=meta["components"],
            method=meta.get("method", "rank"),
            rerank=True,
            strength=meta["strength"],
            rank_power=meta.get("rank_power", 1),
        )
    directory = ROOT / "release"
    directory.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data/raw")
    train_path = data_dir / "train.csv"
    recipe.update(
        name=name,
        config=cfg,
        contrastive_config=contrastive,
        official_sha256=sha256(train_path.read_bytes()).hexdigest(),
        runtime=runtime(recipe["components"]),
    )
    (directory / "release_v2.json").write_text(json.dumps(recipe, indent=2))
    selected_files = []
    if EMBEDDED.intersection(recipe["components"]):
        cache = directory / "official_lusr.npz"
        shutil.copyfile(ROOT / "embeddings/official_lusr.npz", cache)
        selected_files.append(cache)
        source = ROOT / "embeddings/lusr"
        checkpoint = directory / "lusr"
        checkpoint.mkdir(exist_ok=True)
        for path in source.iterdir():
            if path.is_file():
                target = checkpoint / path.name
                if not target.exists() or target.stat().st_size != path.stat().st_size:
                    shutil.copyfile(path, target)
                selected_files.append(target)
    if any(c.startswith("external_") for c in recipe["components"]):
        pool = directory / "external_verified.parquet"
        shutil.copyfile("data/processed/v2/external_verified.parquet", pool)
        selected_files.append(pool)
    started = perf_counter()
    bundle = fit_recipe(recipe, train_path, directory)
    fit_seconds = perf_counter() - started
    model = directory / "v2_final.joblib"
    joblib.dump(bundle, model, compress=3)
    submission_dir = ROOT / "submissions"
    output = submission_dir / "submission.parquet"
    submission = write_submission(directory, data_dir, output)
    corpus = read_passages(train_path, training=True).text.tolist()
    texts = [corpus[i % len(corpus)] for i in range(benchmark_rows)]
    started = perf_counter()
    probabilities = predict(recipe, bundle, texts, directory)
    duration = perf_counter() - started
    if probabilities.shape[0] != benchmark_rows:
        raise ValueError("Stress test produced the wrong row count")
    zip_path = submission_dir / "llmprint_v2_kaggle.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for path in [model, directory / "release_v2.json", *selected_files]:
            archive.write(path, path.relative_to(directory).as_posix())
        for path in sorted(Path("src/llmprint").rglob("*.py")):
            archive.write(path, path.as_posix())
    with ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Packaged archive failed CRC verification")
    details = {
        "recipe": recipe,
        "fit_seconds": fit_seconds,
        "example_rows": len(submission),
        "benchmark_rows": benchmark_rows,
        "benchmark_seconds": duration,
        "archive_bytes": zip_path.stat().st_size,
        "model_bytes": model.stat().st_size,
        "model_sha256": sha256(model.read_bytes()).hexdigest(),
    }
    (REPORTS / "resource_usage.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--benchmark-rows", type=int, default=4000)
    args = parser.parse_args()
    release(args.name, args.benchmark_rows)
