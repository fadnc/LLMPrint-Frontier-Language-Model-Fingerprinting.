"""Evaluate pinned V4 and B on the pre-frozen external provider cohorts."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from v4_checkpoint1 import interval
from v5_baseline import ARTIFACT, OUTPUT, digest
from v5_external_audit import COHORTS, ROOT

from llmprint.constants import MODEL_LABELS
from llmprint.inference.deploy_v22 import Deployment, write_predictions
from llmprint.inference.runtime_v22 import Profile
from llmprint.v4.production import predict


class MeasuredDeployment(Deployment):
    """Capture the same B output that the V4 fusion sees."""

    def combine(self, *args, **kwargs):
        self.base = super().combine(*args, **kwargs)
        return self.base


def run(examples: bool = False, cohort_name: str = "claude") -> None:
    _, classes, manifest_name, suffix = COHORTS[cohort_name]
    release = Path("artifacts/v4/release")
    specialist_release = Path("artifacts/v3_1a/release")
    config = json.loads((release / "manifest.json").read_text())
    spec = json.loads((specialist_release / "manifest.json").read_text())
    slot = version("scikit-learn")
    v4head = joblib.load(release / config["models"][slot]["file"])
    specialist = joblib.load(specialist_release / spec["models"][slot]["file"])
    config.update(claude_classes=spec["claude_classes"], claude_mix=spec["mix"])
    roots = {
        name: Path("artifacts/v2_2") / f"{name}_release"
        for name in ("lexical", "neural")
    }
    revision = json.loads((roots["lexical"] / "manifest.json").read_text())[
        "git_commit"
    ]
    if examples:
        cohort = pd.read_csv("data/raw/test.csv", dtype=str)
    else:
        path = ROOT / f"{cohort_name}_conditional_eval.parquet"
        manifest = json.loads((OUTPUT / manifest_name).read_text())
        if digest(path) != manifest["frozen_sha256"]:
            raise ValueError(
                "Frozen external holdout differs from the pre-evaluation cohort"
            )
        cohort = pd.read_parquet(path)
    stats = ARTIFACT / (
        "example_profile.csv" if examples else f"external_cpu_profile{suffix}.csv"
    )
    profile = Profile(stats, rows=len(cohort))
    started = perf_counter()
    deploy = MeasuredDeployment(roots, "B", revision, profile)
    probs = predict(
        deploy,
        cohort.text.tolist(),
        release / "luar",
        v4head,
        specialist,
        config,
        profile,
    )
    seconds = perf_counter() - started
    if examples:
        path = ARTIFACT / "v4_example.parquet"
        write_predictions(cohort, probs, path, profile)
        previous = pd.read_parquet(
            "artifacts/v2_2/kaggle_deploy/outputs/V4-1/submission.parquet"
        )
        pd.testing.assert_frame_equal(pd.read_parquet(path), previous)
        print(
            f"Pinned V4 reproduces all {len(cohort)} archived Kaggle example rows",
            flush=True,
        )
        return
    idx = pd.Index(MODEL_LABELS).get_indexer(classes)
    gold = pd.Index(classes).get_indexer(cohort.model)
    columns = np.arange(len(classes))
    report = []
    reference = deploy.base[:, idx].argmax(1)
    for name, raw in (("B", deploy.base), ("V4", probs)):
        p = raw[:, idx]
        p = p / p.sum(1, keepdims=True)
        pred = p.argmax(1)
        ci = interval(gold, pred, reference, cohort.prompt_id.to_numpy(), 1000)
        report.append(
            {
                "model": name,
                "rows": len(p),
                "classes": len(classes),
                "conditional_balanced_accuracy": balanced_accuracy_score(gold, pred),
                "conditional_macro_f1": f1_score(gold, pred, average="macro"),
                "conditional_log_loss": log_loss(gold, p, labels=columns),
                "lower_delta_vs_B": ci[0],
                "upper_delta_vs_B": ci[1],
                **{
                    f"recall_{label}": (pred[gold == i] == i).mean()
                    for i, label in enumerate(classes)
                },
            }
        )
    result = pd.DataFrame(report)
    result.to_csv(OUTPUT / f"external_conditional_scores{suffix}.csv", index=False)
    (OUTPUT / f"external_runtime{suffix}.json").write_text(
        json.dumps({"rows": len(cohort), "seconds": seconds}, indent=2) + "\n"
    )
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true")
    parser.add_argument("--cohort", choices=COHORTS, default="claude")
    args = parser.parse_args()
    run(args.examples, args.cohort)
