"""Verify the frozen V6 Claude+Google model without reopening lockbox labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from v4_checkpoint1 import interval, metrics
from v6_baseline import ROOT, data

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER

REPORT = Path("reports/v6_1")
WEIGHTS = ROOT / "specialists" / "factor_D.npz"
ENVIRONMENTS = ("original", "topic", "103", "271")


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(Path("reports/v6/training/frozen_candidate.json").read_text())
    evaluation_record = json.loads(
        Path("reports/v6/training/frozen_external_evaluation.json").read_text()
    )
    if frozen["name"] != "claude_google":
        raise ValueError("Unexpected frozen V6 candidate")
    if frozen["lockbox_accessed_at_freeze"] is not False:
        raise ValueError("Candidate was not frozen before the one-time lockbox check")
    if sha256(WEIGHTS) != frozen["weights_sha256"]:
        raise ValueError("Frozen V6 specialist checksum mismatch")
    training_path = Path("data/external/v6/canonical/publisher_attested.parquet")
    if sha256(training_path) != frozen["training_sha256"]:
        raise ValueError("Frozen V6 training corpus checksum mismatch")

    official, labels, *_ = data()
    rows: list[dict[str, object]] = []
    recalls: list[dict[str, object]] = []
    for env in ENVIRONMENTS:
        candidate = np.load(ROOT / "predictions" / f"{env}_claude_google.npy")
        base_frame = pd.read_csv(ROOT / "predictions" / f"v5_{env}.csv", dtype={"id": str})
        if not np.array_equal(base_frame.id.to_numpy(), official.id.astype(str)):
            raise ValueError(f"V5 prediction rows not aligned for {env}")
        baseline = base_frame[list(MODEL_LABELS)].to_numpy(dtype=np.float64)
        if candidate.shape != baseline.shape or candidate.shape[1] != len(MODEL_LABELS):
            raise ValueError(f"Prediction shape or class count mismatch for {env}")
        if not np.isfinite(candidate).all() or not np.allclose(candidate.sum(1), 1.0):
            raise ValueError(f"Invalid candidate probabilities for {env}")
        if not np.isfinite(baseline).all() or not np.allclose(baseline.sum(1), 1.0):
            raise ValueError(f"Invalid V5 probabilities for {env}")

        result = metrics(labels, candidate)
        baseline_metrics = metrics(labels, baseline)
        low, high = interval(
            labels,
            candidate.argmax(1),
            baseline.argmax(1),
            official.prompt_id.to_numpy(),
            5000,
        )
        rows.append(
            {
                "environment": env,
                "rows": len(official),
                "prompt_groups": int(official.prompt_id.nunique()),
                "candidate_balanced_accuracy": result["balanced_accuracy"],
                "v5_balanced_accuracy": baseline_metrics["balanced_accuracy"],
                "delta_ba": result["balanced_accuracy"] - baseline_metrics["balanced_accuracy"],
                "paired_prompt_ci_low": float(low),
                "paired_prompt_ci_high": float(high),
                "candidate_macro_f1": result["macro_f1"],
                "v5_macro_f1": baseline_metrics["macro_f1"],
                "candidate_log_loss": result["log_loss"],
                "v5_log_loss": baseline_metrics["log_loss"],
                "candidate_brier": result["brier"],
                "v5_brier": baseline_metrics["brier"],
                "candidate_ece_10": result["ece_10"],
                "v5_ece_10": baseline_metrics["ece_10"],
                "candidate_provider_accuracy": result["provider_accuracy"],
                "v5_provider_accuracy": baseline_metrics["provider_accuracy"],
                "candidate_top3": result["top3"],
                "v5_top3": baseline_metrics["top3"],
                "candidate_sha256": sha256(ROOT / "predictions" / f"{env}_claude_google.npy"),
            }
        )
        pred = candidate.argmax(1)
        base_pred = baseline.argmax(1)
        for i, label in enumerate(MODEL_LABELS):
            selected = labels == i
            recalls.append(
                {
                    "environment": env,
                    "model": label,
                    "provider": MODEL_TO_PROVIDER[label],
                    "support": int(selected.sum()),
                    "v5_recall": float(np.mean(base_pred[selected] == i)),
                    "candidate_recall": float(np.mean(pred[selected] == i)),
                    "recall_delta": float(
                        np.mean(pred[selected] == i) - np.mean(base_pred[selected] == i)
                    ),
                }
            )

    pd.DataFrame(rows).to_csv(REPORT / "frozen_specialist_metrics.csv", index=False)
    pd.DataFrame(recalls).to_csv(REPORT / "frozen_specialist_class_recall.csv", index=False)
    architecture = {
        "candidate": "claude_google",
        "base": "V5 independent ensemble, applied to identical rows",
        "encoder": "pinned LUSR; one inference pass; tokenizer cap 256",
        "representations": "masked-mean pooled transformer hidden states 6 and 12; 768 dimensions each",
        "claude_head": "64-unit GELU MLP; dropout 0.2 during training; seed 117; pooled specialist mix 0.30",
        "google_head": "regularized binary LogisticRegression on layer-6 pooled embeddings; C=0.12; trained on official Gemini 3.6/3.8 rows",
        "google_correction": "within 3.6/3.8 probability mass only; 0.30 correction; other Google labels unchanged",
        "class_order": list(MODEL_LABELS),
        "specialist_file": str(WEIGHTS),
        "specialist_sha256": sha256(WEIGHTS),
        "training_rows": frozen["training_rows"],
        "training_corpus_sha256": sha256(training_path),
        "frozen_record": frozen,
        "one_time_conditional_lockbox_result": evaluation_record,
        "lockbox_used_for_any_tuning": False,
        "independent_prediction_invariance": {
            "cuda": json.loads(Path("reports/v6/training/invariance_cuda.json").read_text()),
            "cpu": json.loads(Path("reports/v6/training/invariance_cpu.json").read_text()),
        },
        "runtime_scalability_source": "artifacts/v6_confirm_cuda.log; production candidate was enabled in scripts/v6_confirm.py; 3,100,1000,4000,6000 rows completed",
        "candidate_has_pb115_dependency": False,
    }
    (REPORT / "frozen_specialist_audit.json").write_text(
        json.dumps(architecture, indent=2) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
