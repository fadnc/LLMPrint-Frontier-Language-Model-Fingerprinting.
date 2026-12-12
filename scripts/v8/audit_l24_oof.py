"""Forensic audit of public L24 fold-reader predictions.

This script intentionally marks metrics as exploratory because the companion
artifact recovers fold membership using true labels. It must not be used to
claim unbiased OOF performance or tune a production ensemble.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]
READERS = ("q14v5", "q8v5", "ll8v5")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_seed_zero_folds(train: pd.DataFrame) -> np.ndarray:
    """Recreate the documented sorted-prompt, shuffled round-robin split."""
    prompts = np.asarray(sorted(train["prompt_id"].unique()))
    np.random.RandomState(0).shuffle(prompts)
    fold_by_prompt = {prompt: index % 5 for index, prompt in enumerate(prompts)}
    return train["prompt_id"].map(fold_by_prompt).to_numpy(dtype=np.int8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = pd.read_csv(args.train_csv, dtype={"id": str})
    if train["id"].duplicated().any() or train["prompt_id"].isna().any():
        raise ValueError("Official train IDs must be unique and prompt IDs present")
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    if set(train["model"].unique()) != set(LABELS):
        raise ValueError("Training labels do not match the canonical taxonomy")
    y = train["model"].map(label_to_id).to_numpy(dtype=np.int64)
    candidate_fold = candidate_seed_zero_folds(train)

    result: dict[str, object] = {
        "status": "exploratory_only_invalid_for_oof_claims",
        "reason": "The published extraction recovers per-prompt fold using true labels.",
        "rows": len(train),
        "prompt_groups": int(train["prompt_id"].nunique()),
        "candidate_seed_zero_fold_sizes": np.bincount(candidate_fold, minlength=5).tolist(),
        "readers": {},
    }
    probabilities: dict[str, np.ndarray] = {}

    for reader in READERS:
        path = args.artifact_dir / f"oof_dump_{reader}.npz"
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["ids"].astype(str), train["id"].to_numpy()):
                raise ValueError(f"{reader}: row IDs/order do not match official train")
            if archive["labels"].astype(str).tolist() != LABELS:
                raise ValueError(f"{reader}: class order differs from canonical taxonomy")
            log_probabilities = archive["lp"].astype(np.float64)
            if log_probabilities.shape != (5, len(train), len(LABELS)):
                raise ValueError(f"{reader}: unexpected probability tensor shape")
            if not np.isfinite(log_probabilities).all():
                raise ValueError(f"{reader}: nonfinite values")

        # Recreate the label-dependent fold recovery used by the publisher.
        true_logp = log_probabilities[:, np.arange(len(y)), y]
        inferred: dict[object, int] = {}
        for prompt, row_indices in train.groupby("prompt_id", sort=False).indices.items():
            inferred[prompt] = int(true_logp[:, row_indices].mean(axis=1).argmin())
        recovered_fold = train["prompt_id"].map(inferred).to_numpy(dtype=np.int8)
        agreement = float(np.mean(recovered_fold == candidate_fold))
        p = softmax(log_probabilities[recovered_fold, np.arange(len(y))], axis=1)
        probabilities[reader] = p
        pred = p.argmax(axis=1)
        result["readers"][reader] = {
            "sha256": sha256(path),
            "shape": list(log_probabilities.shape),
            "fold_recovery_matches_candidate_seed_zero": agreement,
            "exploratory_balanced_accuracy_not_oof": float(
                balanced_accuracy_score(y, pred)
            ),
            "exploratory_macro_f1_not_oof": float(
                f1_score(y, pred, labels=np.arange(len(LABELS)), average="macro")
            ),
            "exploratory_log_loss_not_oof": float(
                log_loss(y, p, labels=np.arange(len(LABELS)))
            ),
        }

    weights = {"q14v5": 3.0, "q8v5": 2.0, "ll8v5": 1.0}
    blended_logp = sum(
        weights[name] * np.log(np.clip(probabilities[name], 1e-15, 1.0))
        for name in READERS
    ) / sum(weights.values())
    blend = softmax(blended_logp, axis=1)
    blend_pred = blend.argmax(axis=1)
    result["geometric_3_2_1"] = {
        "exploratory_balanced_accuracy_not_oof": float(
            balanced_accuracy_score(y, blend_pred)
        ),
        "exploratory_macro_f1_not_oof": float(
            f1_score(y, blend_pred, labels=np.arange(len(LABELS)), average="macro")
        ),
        "exploratory_log_loss_not_oof": float(
            log_loss(y, blend, labels=np.arange(len(LABELS)))
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
