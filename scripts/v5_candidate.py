"""Train and test the one pooled candidate selected by the predeclared gate."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from v4_checkpoint1 import interval
from v5_baseline import ARTIFACT, OUTPUT, digest, verify_release
from v5_external_audit import ROOT
from v5_neural_adaptation import fit, predict
from v31a_claude_specialist import CLAUDE, SETTINGS, select_pool

from llmprint.inference.deploy_v22 import Deployment, Encoder, write_predictions
from llmprint.inference.runtime_v22 import Profile
from llmprint.training.v2 import load_data
from llmprint.v4.production import predict as predict_v4
from llmprint.v5.pooled import CLAUDE_COLUMNS, correct, pooled_specialist

TRIAL = Path("artifacts/v5/candidate")


class CapturingEncoder(Encoder):
    """Keep the same embeddings used by the V4 model for a second small head."""

    def encode(self, texts, profile):
        self.vectors = super().encode(texts, profile)
        return self.vectors


def build() -> Path:
    torch.manual_seed(117)
    torch.set_num_threads(2)
    frame, _ = load_data()
    settings = json.loads(SETTINGS.read_text())
    source = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )
    with np.load(ARTIFACT.parent / "embeddings/old_claude_lusr.npz") as data:
        np.testing.assert_array_equal(data["ids"], source.id)
        external = data["vectors"]
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as data:
        np.testing.assert_array_equal(data["ids"], frame.id)
        official = data["vectors"][frame.model.isin(CLAUDE)]
    x = np.vstack([official, external])
    y = pd.Index(CLAUDE).get_indexer(
        pd.concat([frame[frame.model.isin(CLAUDE)].model, source.model])
    )
    scale = StandardScaler().fit(x)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(64, len(CLAUDE)),
    )
    fit(model, scale.transform(x), y, 8, 0.001, 571)
    TRIAL.mkdir(parents=True, exist_ok=True)
    file = TRIAL / "pooled_claude.npz"
    np.savez(
        file,
        mean=scale.mean_,
        scale=scale.scale_,
        w0=model[0].weight.detach().numpy(),
        b0=model[0].bias.detach().numpy(),
        w1=model[3].weight.detach().numpy(),
        b1=model[3].bias.detach().numpy(),
    )
    with np.load(file) as weights:
        np.testing.assert_allclose(
            pooled_specialist(x[:64], weights),
            predict(model, scale.transform(x[:64])),
            atol=2e-6,
            rtol=0,
        )
    return file


def run(rows: int) -> None:
    pins = verify_release()
    file = TRIAL / "pooled_claude.npz"
    if not file.is_file():
        file = build()
    lexical = Path("artifacts/v2_2/lexical_release")
    neural = Path("artifacts/v2_2/neural_release")
    release = Path("artifacts/v4/release")
    claude_release = Path("artifacts/v3_1a/release")
    config = json.loads((release / "manifest.json").read_text())
    claude = json.loads((claude_release / "manifest.json").read_text())
    slot = version("scikit-learn")
    v4_head = joblib.load(release / config["models"][slot]["file"])
    claude_head = joblib.load(claude_release / claude["models"][slot]["file"])
    config.update(claude_classes=claude["claude_classes"], claude_mix=claude["mix"])
    if rows == 300:
        holdout = ROOT / "claude_conditional_eval.parquet"
        expected = json.loads((OUTPUT / "external_source_manifest.json").read_text())[
            "frozen_sha256"
        ]
        if digest(holdout) != expected:
            raise ValueError("External cohort changed after selection")
        batch = pd.read_parquet(holdout)
    elif rows == 3:
        batch = pd.read_csv("data/raw/test.csv", dtype=str)
    else:
        train = pd.read_csv("data/raw/train.csv", dtype=str)
        order = np.random.default_rng(571).permutation(len(train))
        batch = pd.DataFrame(
            {
                "id": [f"rehearsal-{i:05}" for i in range(rows)],
                "text": train.text.iloc[np.resize(order, rows)].to_numpy(),
            }
        )
    batch_input = batch[["id", "text"]]
    profile_file = ARTIFACT / f"candidate_profile_{rows}.csv"
    if profile_file.exists():
        profile_file = ARTIFACT / f"candidate_profile_{rows}_{int(perf_counter())}.csv"
    profile = Profile(profile_file, rows=rows)
    revision = json.loads((lexical / "manifest.json").read_text())["git_commit"]
    start = perf_counter()
    deploy = Deployment({"lexical": lexical, "neural": neural}, "B", revision, profile)
    recorder = CapturingEncoder(deploy.checkpoint, profile, deploy.threads)
    deploy.encoder = recorder
    base = predict_v4(
        deploy,
        batch_input.text.tolist(),
        release / "luar",
        v4_head,
        claude_head,
        config,
        profile,
    )
    with np.load(file) as weights, profile.stage("pooled_specialist"):
        probabilities = correct(base, pooled_specialist(recorder.vectors, weights))
    write_predictions(
        batch_input,
        probabilities,
        ARTIFACT / f"pooled_candidate_{rows}.parquet",
        profile,
    )
    run_manifest = {
        "rows": rows,
        "wall_seconds": perf_counter() - start,
        "candidate_sha256": digest(file),
        "candidate_bytes": file.stat().st_size,
        "artifact_pins": pins,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    (OUTPUT / f"candidate_benchmark_{rows}.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )
    print(run_manifest, flush=True)
    if rows == 300:
        gold = pd.Index(CLAUDE).get_indexer(batch.model)
        base_pred = base[:, CLAUDE_COLUMNS].argmax(1)
        predicted = probabilities[:, CLAUDE_COLUMNS].argmax(1)
        low, high = interval(
            gold, predicted, base_pred, batch.prompt_id.to_numpy(), 1000
        )
        report = {
            "rows": len(batch),
            "class_count": len(CLAUDE),
            "v4_conditional_ba": balanced_accuracy_score(gold, base_pred),
            "candidate_conditional_ba": balanced_accuracy_score(gold, predicted),
            "candidate_conditional_f1": f1_score(gold, predicted, average="macro"),
            "paired_lower": low,
            "paired_upper": high,
        }
        (OUTPUT / "candidate_external_claude.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int, choices=(3, 100, 300, 1000, 4000, 6000))
    run(parser.parse_args().rows)
