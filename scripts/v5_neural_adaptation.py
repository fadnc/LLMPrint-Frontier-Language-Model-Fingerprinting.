"""Test source pretraining of a neural Claude specialist on official prompt folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from v4_checkpoint1 import interval, metrics
from v5_baseline import ARTIFACT, OUTPUT
from v31a_claude_specialist import CLAUDE, CLAUDE_MASK, SETTINGS, blend, select_pool

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.features.lusr import encode
from llmprint.training.v2 import load_data


def fit(model, x, y, epochs, learning_rate, seed):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.03
    )
    rng = np.random.default_rng(seed)
    x, y = torch.from_numpy(x).float(), torch.from_numpy(y)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            indices = order[start : start + 64]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return model(torch.from_numpy(x).float()).softmax(1).numpy()


def run(environment: str = "original"):
    start = perf_counter()
    torch.set_num_threads(2)
    frame, folds = load_data()
    suffix = "" if environment == "original" else f"_{environment}"
    v4_path = ARTIFACT / "champion_v4_oof.csv"
    if environment == "topic":
        topics = (
            pd.read_csv(OUTPUT / "topic_partition_571.csv").set_index("prompt_id").topic
        )
        folds = frame.prompt_id.map(topics).to_numpy()
        v4_path = ARTIFACT / "V4_topic_571.csv"
    elif environment != "original":
        v4_path = ARTIFACT / f"V4_grouped_{environment}.csv"
        folds = frame.id.map(
            pd.read_csv(v4_path, dtype={"id": str}).set_index("id").fold
        ).to_numpy()
    v4, _ = read_oof(v4_path, frame, folds)
    settings = json.loads(SETTINGS.read_text())
    source = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )
    cache = ARTIFACT.parent / "embeddings"
    cache.mkdir(exist_ok=True)
    cached_embedding = cache / "old_claude_lusr.npz"
    if cached_embedding.is_file():
        with np.load(cached_embedding) as archive:
            np.testing.assert_array_equal(archive["ids"], source.id)
            x_external = archive["vectors"]
    else:
        x_external = encode(
            source.text.tolist(), Path("artifacts/v2_2/neural_release/lusr")
        )
        np.savez_compressed(
            cached_embedding, ids=source.id.to_numpy(dtype=str), vectors=x_external
        )
    external_y = pd.Index(CLAUDE).get_indexer(source.model)
    y = pd.Index(CLAUDE).get_indexer(frame.model)
    full_y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as archive:
        np.testing.assert_array_equal(archive["ids"], frame.id)
        x = archive["vectors"]
    candidates = {
        name: np.empty((len(frame), len(CLAUDE)))
        for name in ("official_only", "external_only", "pooled", "pretrain_then_adapt")
    }
    for fold in np.unique(folds):
        train, valid = (folds != fold) & (y >= 0), folds == fold
        for name, out in candidates.items():
            torch.manual_seed(117 + fold)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 64),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(64, len(CLAUDE)),
            )
            if name == "official_only":
                scale = StandardScaler().fit(x[train])
                fit(model, scale.transform(x[train]), y[train], 11, 0.001, 571)
            elif name == "pooled":
                pooled_x = np.vstack([x[train], x_external])
                scale = StandardScaler().fit(pooled_x)
                fit(
                    model,
                    scale.transform(pooled_x),
                    np.r_[y[train], external_y],
                    8,
                    0.001,
                    571,
                )
            else:
                scale = StandardScaler().fit(x_external)
                fit(model, scale.transform(x_external), external_y, 8, 0.001, 571)
                if name == "pretrain_then_adapt":
                    fit(model, scale.transform(x[train]), y[train], 3, 0.0003, 571)
            out[valid] = predict(model, scale.transform(x[valid]))
        print(f"Neural adaptation fold {fold} complete", flush=True)
    rows, strata = [], []
    lengths = pd.cut(
        frame.text.str.split().str.len(), [0, 75, 125, 175, 10000], right=False
    )
    supported = y >= 0
    for name, probability in {"same_rows_V4": v4[:, CLAUDE_MASK], **candidates}.items():
        p = v4 if name == "same_rows_V4" else blend(v4, probability, 0.30)
        low, high = interval(
            full_y, p.argmax(1), v4.argmax(1), frame.prompt_id.to_numpy(), 1000
        )
        rows.append(
            {
                "adaptation": name,
                "conditional_ba": balanced_accuracy_score(
                    y[supported], probability[supported].argmax(1)
                ),
                **metrics(full_y, p),
                "lower": low,
                "upper": high,
            }
        )
        if name in {"same_rows_V4", "pooled"}:
            for length in lengths.unique():
                held = lengths.eq(length).to_numpy()
                low, high = interval(
                    full_y[held],
                    p[held].argmax(1),
                    v4[held].argmax(1),
                    frame.prompt_id.to_numpy()[held],
                    1000,
                )
                more = metrics(full_y[held], p[held])
                strata.append(
                    {
                        "model": name,
                        "stratum": length,
                        "rows": int(held.sum()),
                        **more,
                        "lower": low,
                        "upper": high,
                    }
                )
    pd.DataFrame(strata).to_csv(
        OUTPUT / f"neural_adaptation_length{suffix}.csv", index=False
    )
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / f"neural_adaptation_results{suffix}.csv", index=False)
    print(table.to_string(index=False), flush=True)
    (
        OUTPUT
        / (
            f"neural_adaptation_runtime{suffix}.json"
            if suffix
            else "neural_adaptation_evaluation_runtime.json"
        )
    ).write_text(
        json.dumps(
            {"seconds": perf_counter() - start, "external_rows": len(source)}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment", choices=("original", "topic", "103", "271"), default="original"
    )
    run(parser.parse_args().environment)
