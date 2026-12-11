"""Freeze and confirm the multi-layer Claude factorial arm if it qualifies."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from v4_checkpoint1 import interval
from v6_baseline import CORPUS, REPORT, ROOT, data, digest, fit_head
from v6_train import fixed_budget, read, represent
from v31a_claude_specialist import CLAUDE

from llmprint.inference.deploy_v22 import Deployment, write_predictions
from llmprint.inference.runtime_v22 import Profile
from llmprint.v4.production import predict as predict_v4
from llmprint.v5.pooled import CLAUDE_COLUMNS, correct, pooled_specialist
from llmprint.v6.fingerprinting import FingerprintEncoder, correct_google

HEAD = ROOT / "specialists" / "factor_D.npz"


def freeze() -> None:
    """Refit the prespecified head on admitted data after the selection gate."""
    candidates = pd.read_csv(REPORT / "candidate_ranking.csv")
    eligible = candidates.loc[candidates.passes_metrics]
    if eligible.empty or eligible.iloc[0].experiment not in {
        "factor_D",
        "claude_google",
    }:
        raise ValueError(
            "The multi-layer finalist did not qualify for lockbox evaluation"
        )
    candidate = eligible.iloc[0].experiment
    if HEAD.exists():
        record = json.loads((REPORT / "frozen_candidate.json").read_text())
        if digest(HEAD) != record["weights_sha256"] or record["name"] != candidate:
            raise ValueError("Frozen candidate payload changed")
        return
    torch.set_num_threads(2)
    official, *_ = data()
    ext = pd.read_parquet(CORPUS / "publisher_attested.parquet")
    labels = pd.Index(CLAUDE)
    chosen = labels.get_indexer(official.model) >= 0
    selected = fixed_budget(ext[ext.model.isin(CLAUDE)], 21005, 117)
    x = np.vstack(
        [
            represent(read("official"), [6, 12])[chosen],
            represent(read("external"), [6, 12])[selected],
        ]
    )
    y = labels.get_indexer(
        pd.concat([official.model[chosen], ext.model.iloc[selected]])
    )
    model, scale = fit_head(x, y, 117)
    google = {}
    if candidate == "claude_google":
        gy = pd.Index(["gemini-3.6-flash", "gemini-3.8-flash"]).get_indexer(
            official.model
        )
        gx = represent(read("official"), [6])[gy >= 0]
        gs = StandardScaler().fit(gx)
        gm = LogisticRegression(C=0.12, max_iter=300, class_weight="balanced").fit(
            gs.transform(gx), gy[gy >= 0]
        )
        coef = gm.coef_[0] / gs.scale_
        google = {
            "google_coef": coef,
            "google_intercept": gm.intercept_[0] - gs.mean_ @ coef,
        }
    HEAD.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        HEAD,
        mean=scale.mean_,
        scale=scale.scale_,
        w0=model[0].weight.detach().numpy(),
        b0=model[0].bias.detach().numpy(),
        w1=model[3].weight.detach().numpy(),
        b1=model[3].bias.detach().numpy(),
        **google,
    )
    from v6_baseline import predict

    with np.load(HEAD) as weights:
        np.testing.assert_allclose(
            pooled_specialist(x[:64], weights),
            predict(model, scale.transform(x[:64])),
            atol=2e-6,
            rtol=0,
        )
    (REPORT / "frozen_candidate.json").write_text(
        json.dumps(
            {
                "name": candidate,
                "research_commit": check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "seed": 117,
                "mix": 0.30,
                "layers": [6, 12],
                "training_rows": len(y),
                "weights_sha256": digest(HEAD),
                "training_sha256": digest(CORPUS / "publisher_attested.parquet"),
                "class_order": list(CLAUDE),
                "lockbox_accessed_at_freeze": False,
            },
            indent=2,
        )
        + "\n"
    )


def verify_local(lockbox: bool, sizes: list[int]) -> None:
    """Exercise production inputs and optionally score the single frozen holdout."""
    freeze()
    timer = perf_counter()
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
    revision = json.loads((lexical / "manifest.json").read_text())["git_commit"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = ROOT / "submissions"
    output.mkdir(exist_ok=True)
    profile = Profile(output / f"profile_{device}.csv", rows=0)
    deploy = Deployment({"lexical": lexical, "neural": neural}, "B", revision, profile)
    encoder = FingerprintEncoder(deploy.checkpoint, profile, deploy.threads)
    deploy.encoder = encoder
    init = perf_counter() - timer
    with (
        np.load(HEAD) as weights,
        np.load("artifacts/v5/release/pooled_claude.npz") as v5,
    ):

        def infer(texts):
            deploy.encoder = encoder
            base = predict_v4(
                deploy, texts, release / "luar", v4_head, claude_head, config, profile
            )
            return (
                correct_google(
                    correct(base, pooled_specialist(encoder.fingerprints, weights)),
                    encoder.fingerprints,
                    weights,
                ),
                correct(base, pooled_specialist(encoder.final_vectors, v5)),
            )

        original = pd.read_csv("data/raw/train.csv", usecols=["text"])
        order = np.random.default_rng(571).permutation(len(original))
        measures = []
        for count in sizes:
            frame = pd.DataFrame(
                {
                    "id": [f"v6-{i:05}" for i in range(count)],
                    "text": original.text.iloc[np.resize(order, count)].to_numpy(),
                }
            )
            tick = perf_counter()
            p, _ = infer(frame.text.tolist())
            write_predictions(frame, p, output / f"{device}_{count}.parquet", profile)
            measures.append(
                {
                    "device": device,
                    "rows": count,
                    "inference_seconds": perf_counter() - tick,
                    "init_seconds": init,
                }
            )
            pd.DataFrame(measures).to_csv(
                REPORT / f"deployment_runtime_{device}.csv", index=False
            )
            if count == 3:
                reversed_p, _ = infer(frame.text.iloc[::-1].tolist())
                single = np.vstack([infer([value])[0] for value in frame.text])
                np.testing.assert_allclose(p, single, atol=5e-4, rtol=0)
                np.testing.assert_allclose(p, reversed_p[::-1], atol=5e-4, rtol=0)
                np.save(output / f"{device}_3.npy", p)
                (REPORT / f"invariance_{device}.json").write_text(
                    json.dumps(
                        {
                            "singleton_max_abs_diff": float(abs(p - single).max()),
                            "reverse_max_abs_diff": float(
                                abs(p - reversed_p[::-1]).max()
                            ),
                        },
                        indent=2,
                    )
                )
            print(device, count, measures[-1], flush=True)
        if lockbox:
            path = CORPUS / "independent_evaluation.parquet"
            manifest = json.loads(
                Path("reports/v6/data/corpus_summary.json").read_text()
            )
            if digest(path) != manifest["corpora"][path.name]["sha256"]:
                raise ValueError("Lockbox checksum changed")
            frame = pd.read_parquet(path)
            p, baseline = infer(frame.text.to_list())
            y = pd.Index(CLAUDE).get_indexer(frame.model)
            candidate = p[:, CLAUDE_COLUMNS].argmax(1)
            champion = baseline[:, CLAUDE_COLUMNS].argmax(1)
            low, high = interval(
                y, candidate, champion, frame.prompt_ancestry_id.to_numpy(), 1000
            )
            report = {
                "rows": len(y),
                "class_coverage": frame.model.value_counts().to_dict(),
                "prompt_ancestries": frame.prompt_ancestry_id.nunique(),
                "conditional_v6_ba": balanced_accuracy_score(y, candidate),
                "conditional_v5_ba": balanced_accuracy_score(y, champion),
                "conditional_v6_f1": f1_score(y, candidate, average="macro"),
                "paired_ci": [float(low), float(high)],
                "predictions": "five-class conditional",
            }
            (REPORT / "frozen_external_evaluation.json").write_text(
                json.dumps(report, indent=2)
            )
            print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lockbox", action="store_true")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[3, 100, 1000, 4000, 6000]
    )
    args = parser.parse_args()
    verify_local(args.lockbox, args.sizes)
