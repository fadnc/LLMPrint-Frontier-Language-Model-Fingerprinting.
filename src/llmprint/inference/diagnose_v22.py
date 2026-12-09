"""Scalability rehearsal using only official training passage text."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from llmprint.inference.deploy_v22 import (
    VARIANTS,
    Deployment,
    check_source,
    write_predictions,
)
from llmprint.inference.runtime_v22 import Profile

SIZES = (3, 100, 1000, 2699, 4000, 6000)


def rehearsal(
    roots: dict[str, Path],
    revision: str,
    train: Path,
    output: Path,
    threads=2,
    sizes=SIZES,
    variant="D",
    tag="scalability",
):
    """Load once, reuse component outputs to measure each applicable variant."""
    output.mkdir(parents=True, exist_ok=True)
    log = output / f"{tag}_profile.csv"
    # Only the text column is read. IDs and labels never enter the prediction inputs.
    corpus = pd.read_csv(train, usecols=["text"], dtype=str, keep_default_na=False).text
    order = np.random.default_rng(42).permutation(len(corpus))
    profile = Profile(log, run=tag, threads_requested=threads, batch_rows=0)
    start = perf_counter()
    with profile.stage("cold_load_total"):
        deploy = Deployment(roots, variant, revision, profile, threads)
        check_source(roots["lexical"] / "src")
    cold_load = perf_counter() - start
    results = []
    for batch_index, n in enumerate(sizes):
        profile = Profile(log, run=tag, threads_requested=threads, batch_rows=n)
        texts = corpus.iloc[np.resize(order, n)].tolist()
        test = pd.DataFrame(
            {"id": [f"rehearsal-{i:06d}" for i in range(n)], "text": texts}
        )
        start = perf_counter()
        with profile.stage("shared_components_total"):
            arrays = deploy.components(texts, profile)
        shared = perf_counter() - start
        for candidate in VARIANTS:
            if candidate > variant:
                break
            start = perf_counter()
            p = deploy.combine(arrays, texts, candidate, profile)
            post = perf_counter() - start
            write_predictions(
                test, p, output / f"rehearsal_{candidate}_{n}.parquet", profile
            )
            results.append(
                {
                    "run": tag,
                    "threads": threads,
                    "rows": n,
                    "variant": candidate,
                    "temperature": "first_batch" if batch_index == 0 else "warm",
                    "cold_load_seconds": cold_load,
                    "shared_components_seconds": shared,
                    "variant_postprocess_seconds": post,
                    "valid_rows": len(p),
                }
            )
        if deploy.encoder is not None:
            profile.torch, profile.cuda = deploy.encoder.torch, deploy.encoder.cuda
    stages = pd.read_csv(log)
    for row in results:
        view = stages.loc[stages.batch_rows.eq(row["rows"])]
        component_names = [f"{name}_predict" for name in VARIANTS[row["variant"]]]
        if row["variant"] != "A":
            component_names += [
                "torch_import",
                "torch_config",
                "transformers_import",
                "transformers_auto_classes",
                "tokenizer_load",
                "checkpoint_load",
                "device_transfer",
                "lusr_encode",
            ]
        row["component_seconds"] = view.loc[
            view.stage.isin(component_names), "wall_seconds"
        ].sum()
        row["estimated_variant_seconds"] = (
            row["component_seconds"] + row["variant_postprocess_seconds"]
        )
        # These high-water marks cover the shared diagnostic process, including D.
        for key in ("peak_rss_bytes", "gpu_peak_allocated", "gpu_peak_reserved"):
            row[key] = view[key].max()
    result = pd.DataFrame(results)
    result.to_csv(output / f"{tag}_results.csv", index=False)
    print(result.to_string(index=False), flush=True)
    return result
