"""Verify V6 inputs and reconstruct V5 on each archived outer partition."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from v4_checkpoint1 import metrics
from v5_baseline import ARTIFACT as V5
from v5_baseline import digest, verify_release
from v5_neural_adaptation import fit, predict
from v31a_claude_specialist import CLAUDE, SETTINGS, blend, select_pool

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.training.v2 import load_data
from llmprint.v6.sources import normalized, prompt_key

ROOT = Path("artifacts/v6")
REPORT = Path("reports/v6/training")
CORPUS = Path("data/external/v6/canonical")
PARTITIONS = {
    "original": ("champion_v4_oof.csv", ""),
    "topic": ("V4_topic_571.csv", "_topic"),
    "103": ("V4_grouped_103.csv", "_103"),
    "271": ("V4_grouped_271.csv", "_271"),
}


def get_old():
    settings = json.loads(SETTINGS.read_text())
    return select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )


def data():
    official, original = load_data()
    labels = pd.Index(MODEL_LABELS).get_indexer(official.model)
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], official.id)
        x = cache["vectors"]
    old = get_old()
    with np.load("artifacts/v5/embeddings/old_claude_lusr.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], old.id)
        prior = cache["vectors"]
    return official, labels, original, x, old, prior


def partitions(official, original):
    for name, (filename, _) in PARTITIONS.items():
        path = V5 / filename
        folds = (
            original
            if name == "original"
            else official.id.map(
                pd.read_csv(path, dtype={"id": str}).set_index("id").fold
            ).to_numpy()
        )
        for fold in np.unique(folds):
            keep = folds == fold
            if set(official.prompt_id[keep]) & set(
                official.prompt_id[~keep]
            ) or official.model[keep].nunique() != len(MODEL_LABELS):
                raise ValueError(f"Invalid grouped partition {name} {fold}")
        yield name, folds, read_oof(path, official, folds)[0]


def fit_head(train, labels, seed, weights=None, external=None):
    """Fit the fixed V5 GELU head and return its preprocessing and parameters."""
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(train.shape[1], 64),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(64, len(CLAUDE)),
    )
    scale = StandardScaler().fit(train)
    if external is not None:
        features, outcomes = external
        fit(model, scale.transform(features), outcomes, 8, 0.001, 571)
        fit(model, scale.transform(train), labels, 3, 0.0003, 571)
    else:
        if weights is not None:
            train, labels = train[weights], labels[weights]
        fit(model, scale.transform(train), labels, 8, 0.001, 571)
    return model, scale


def head(train, labels, valid, seed, weights=None, external=None):
    model, scale = fit_head(train, labels, seed, weights, external)
    return predict(model, scale.transform(valid))


def main():
    torch.set_num_threads(2)
    for directory in (ROOT / "predictions", REPORT):
        directory.mkdir(parents=True, exist_ok=True)
    pins = verify_release()
    release = Path("artifacts/v5/release")
    v5 = json.loads(Path("reports/v5/execution_manifest.json").read_text())
    deployed = v5["v5_deployment"]["dataset"]["manifest_sha256"]
    if digest(release / "manifest.json") != deployed:
        raise ValueError("V5 manifest mismatch")
    recipe = json.loads((release / "manifest.json").read_text())
    for name, sha in recipe["files"].items():
        if digest(release / name) != sha:
            raise ValueError(f"V5 file changed: {name}")
    corpus = json.loads(Path("reports/v6/data/corpus_summary.json").read_text())
    for name, item in corpus["corpora"].items():
        if digest(CORPUS / name) != item["sha256"]:
            raise ValueError(f"V6 file changed: {name}")
    official, labels, original, x, old, prior = data()
    admitted = pd.read_parquet(
        CORPUS / "publisher_attested.parquet", columns=["normalized_text_sha256"]
    )
    overlap = int(
        old.text.map(lambda t: hash_text(normalized(t)))
        .isin(admitted.normalized_text_sha256)
        .sum()
    )
    lock = pd.read_parquet(
        CORPUS / "independent_evaluation.parquet",
        columns=["normalized_text_sha256", "prompt_text"],
    )
    earlier = [
        pd.read_parquet(
            Path("artifacts/v5/source-audit") / f"{role}_conditional_eval.parquet",
            columns=["text", "prompt_id"],
        )
        for role in ("claude", "openai")
    ]
    earlier = pd.concat(earlier)
    earlier_prompts = pd.read_csv("artifacts/v5/source-audit/prompts.csv")
    joined_prompts = earlier_prompts.loc[
        earlier_prompts.prompt_id.isin(earlier.prompt_id), "prompt"
    ].dropna()
    lock_overlap = {
        "text": int(
            lock.normalized_text_sha256.isin(
                earlier.text.map(lambda t: hash_text(normalized(t)))
            ).sum()
        ),
        "prompt": int(
            lock.prompt_text.map(prompt_key).isin(joined_prompts.map(prompt_key)).sum()
        ),
    }
    k = pd.Index(CLAUDE).get_indexer(official.model)
    ey = pd.Index(CLAUDE).get_indexer(old.model)
    results = []
    for name, folds, v4 in partitions(official, original):
        out = v4.copy()
        for fold in np.unique(folds):
            train, held = ((folds != fold) & (k >= 0)), folds == fold
            out[held] = blend(
                v4[held],
                head(
                    np.vstack([x[train], prior]),
                    np.r_[k[train], ey],
                    x[held],
                    117 + fold,
                ),
                0.30,
            )
        result = metrics(labels, out)
        reported = (
            pd.read_csv(
                Path("reports/v5")
                / f"neural_adaptation_results{PARTITIONS[name][1]}.csv"
            )
            .set_index("adaptation")
            .loc["pooled", "balanced_accuracy"]
        )
        np.testing.assert_allclose(result["balanced_accuracy"], reported, atol=1e-12)
        frame = pd.DataFrame(out, columns=MODEL_LABELS)
        frame.insert(0, "id", official.id)
        frame.to_csv(ROOT / "predictions" / f"v5_{name}.csv", index=False)
        results.append({"environment": name, **result})
        print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(REPORT / "baseline_metrics.csv", index=False)
    (REPORT / "execution_manifest.json").write_text(
        json.dumps(
            {
                "class_order": list(MODEL_LABELS),
                "v5_manifest": deployed,
                "other_release_pins": pins,
                "v5_rows_recovered_in_v6": overlap,
                "v5_external_rows": len(old),
                "prior_evaluation_overlap": lock_overlap,
                "lock_labels_read": False,
                "verified_input_parquets": len(corpus["corpora"]),
                "v5_existing_invariance": v5["v5_candidate_local"]["invariance"],
                "v5_notebook_cpu_gpu_labels": v5["v5_deployment"][
                    "production_example_label_agreement"
                ],
                "official_sha256": digest(Path("data/raw/train.csv")),
            },
            indent=2,
        )
        + "\n"
    )


def hash_text(text):
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    main()
