"""Write a reproducibility manifest for the V11 cached-feature experiment."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    report = ROOT / "reports" / "v11"
    cache = ROOT / "artifacts" / "v6" / "embeddings"
    files = {
        "official_training_csv": ROOT / "data/raw/train.csv",
        "publisher_attested_parquet": ROOT
        / "data/external/v6/canonical/publisher_attested.parquet",
        "official_mean_cache": cache / "official_mean.npy",
        "external_mean_cache": cache / "external_mean.npy",
        "gemini_results": report / "gemini_specialist_results.csv",
    }
    manifest = {
        "phase": "LLMPrint V11 provider specialists",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "branch": git_value("branch", "--show-current"),
        "head_commit_before_manifest": git_value("rev-parse", "HEAD"),
        "working_tree_preserved_user_changes": True,
        "evaluation": {
            "environments": [
                "original_grouped_seed_42",
                "topic_held_out",
                "grouped_seed_103",
                "grouped_seed_271",
            ],
            "base_oof": "V5 reconstructed and checksum-pinned OOF probabilities from V6",
            "official_rows": 2699,
            "official_prompt_groups": 150,
            "classes": 18,
            "v9_oof_available": False,
            "external_lockbox_labels_read": False,
        },
        "specialist": {
            "representations": [
                "mean layer 6",
                "mean layer 6 concatenated with mean layer 12",
            ],
            "classifier": "fold-local StandardScaler + LogisticRegression(C=0.12, max_iter=1000)",
            "arms": [
                "official-only four-class",
                "official-only three-class",
                "external-only three-class",
                "equal-class/source pooled three-class",
                "3.6/3.8 controls",
            ],
            "fusion": "arithmetic, mass-preserving, strength=0.30",
            "external_gemini_37_rows": 0,
            "google_external_training_terms_status": "UNRESOLVED; external-only and pooled exploratory run artifacts quarantined",
            "future_external_training_enabled": False,
        },
        "verified_file_sha256": {key: sha256(path) for key, path in files.items()},
        "verified_corpus_manifest_sha256": sha256(
            ROOT / "data/external/v6/manifests/corpus.json"
        ),
        "runtime": {
            "execution_device": "CPU for cached-feature classifier fits",
            "backbone_loaded": False,
            "elapsed_seconds": None,
            "peak_ram_bytes": None,
            "reason": "The run was not instrumented for wall time or process peak RAM; no precise values are inferred.",
            "historical_lusr_external_extraction_seconds": 119.63128220001818,
            "historical_lusr_peak_vram_bytes": 475443200,
        },
        "deployment": {
            "candidate_submitted": False,
            "reason": "No V9-aligned OOF matrix; V5-based gains are small and prompt-bootstrap intervals cross zero.",
            "production_champion": {
                "version": "V9-C",
                "submission_id": "59795450",
                "public_balanced_accuracy": 0.605,
            },
            "authenticated_submission_history_checked": True,
            "submission_quota_remaining": None,
            "submission_quota_note": "The supported Kaggle CLI reports submission history but not remaining daily competition submissions.",
            "gpu_quota_last_checked": {
                "remaining_hours": 27.10,
                "total_hours": 30.0,
                "refresh_utc": "2026-12-19T00:00:00+00:00",
            },
        },
    }
    (report / "execution_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
