"""Fit the screened Claude specialist for offline inference on Kaggle."""

import json
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits
from v31a_claude_specialist import CLAUDE, SETTINGS, fit_specialist, select_pool

from llmprint.training.v2 import load_data

ROOT = Path("artifacts/v3_1a/release")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    settings = json.loads(SETTINGS.read_text())
    compatibility = version("scikit-learn")
    if compatibility not in {"1.6.1", "1.7.1"}:
        raise ValueError(f"Unverified scikit-learn version {compatibility}")
    source = Path("artifacts/v3_1a/claude_screened.parquet")
    audit = json.loads(Path("reports/v3_1a/claude_source_audit.json").read_text())
    if digest(source) != audit["screened_file_sha256"]:
        raise ValueError("Screened dataset digest mismatch")
    data, _ = load_data()
    train = data[data.model.isin(CLAUDE)]
    pool = select_pool(pd.read_parquet(source), settings)
    with threadpool_limits(limits=settings["threads"]):
        classifier = fit_specialist(train, pool, settings)
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / f"claude-head-{compatibility}.joblib"
    joblib.dump(classifier, target, compress=3)
    manifest_path = ROOT / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.is_file()
        else {"release": "llmprint-v3-1a-claude-r1", "models": {}}
    )
    manifest.update(
        claude_classes=CLAUDE.tolist(),
        mix=settings["specialist_mix"],
        external_rows=len(pool),
        external_license=audit["license"],
        external_source=audit["source"],
        screened_sha256=audit["screened_file_sha256"],
    )
    manifest["models"][compatibility] = {"file": target.name, "sha256": digest(target)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Packaged {len(pool)} rows' fitted specialist for {compatibility}", flush=True
    )


if __name__ == "__main__":
    main()
