"""Audit the public Claude corpus and materialize screened V3.1a candidates."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from llmprint.constants import MODEL_TO_PROVIDER
from llmprint.data.official import read_passages
from llmprint.data.v2 import normalized, overlaps

SOURCE = Path("data/external/claude-extra 24k")
OUTPUT = Path("artifacts/v3_1a")
DOWNLOAD = OUTPUT / "source-verification"
PUBLIC = "https://www.kaggle.com/datasets/kaanefekeles/ntl-claude-api-generations"


def main():
    metadata = json.loads((DOWNLOAD / "dataset-metadata.json").read_text())["info"]
    if metadata["datasetId"] != 14095347 or metadata["licenses"] != [
        {"name": "CC0-1.0"}
    ]:
        raise ValueError("Unexpected Kaggle dataset identity or license")
    source_hashes = {}
    with ZipFile(DOWNLOAD / "ntl-claude-api-generations.zip") as archive:
        for name in (
            "README.md",
            "claude_generations.csv",
            "claude_generations.parquet",
        ):
            expected = hashlib.sha256(archive.read(name)).hexdigest()
            actual = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError(
                    f"Local bytes differ from the public Kaggle archive: {name}"
                )
            source_hashes[name] = actual

    official = read_passages(Path("data/raw/train.csv"), training=True)
    data = pd.read_parquet(SOURCE / "claude_generations.parquet")
    claude = {
        label
        for label, provider in MODEL_TO_PROVIDER.items()
        if provider == "Anthropic"
    }
    if data.id.duplicated().any() or set(data.model) != claude:
        raise ValueError("Unexpected IDs or Claude model labels")
    if (
        data[["id", "model", "text", "prompt_id", "prompt", "api_model"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Missing required corpus fields")
    if data.groupby("prompt_id").prompt.nunique().max() != 1:
        raise ValueError("Prompt ancestry contains conflicting prompt text")
    api_match = data.api_model.eq(data.model)
    replay = data.prompt_type.ne("new_prompt") | data.prompt_id.isin(official.prompt_id)
    prompts = data.loc[~replay, ["prompt_id", "prompt"]].drop_duplicates()
    replays = data.loc[replay, "prompt"].drop_duplicates().tolist()
    near_prompt = prompts.loc[
        overlaps(prompts.prompt.tolist(), replays, 0.78), "prompt_id"
    ]
    canonical = data.text.map(normalized)
    exact_text = canonical.isin(set(official.text.map(normalized)))
    near_text = overlaps(data.text.tolist(), official.text.tolist(), 0.86)
    external_ancestry = data.prompt.map(normalized)
    risk = replay | data.prompt_id.isin(near_prompt) | exact_text | near_text
    ancestry_risk = external_ancestry.isin(external_ancestry[risk])
    quality = data.text.str.split().str.len().between(40, 250)
    quality &= data.stop_reason.eq("end_turn") & ~data.text.str.contains(
        "\ufffd", regex=False
    )
    duplicate = canonical.duplicated(keep=False)
    valid = ~(ancestry_risk | duplicate) & quality & api_match
    clean = data.loc[valid, ["id", "model", "text", "prompt_id"]].copy()
    clean["ancestry"] = external_ancestry[valid].map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    )
    clean.to_parquet(OUTPUT / "claude_screened.parquet", index=False)
    report = {
        "source": PUBLIC,
        "kaggle_dataset_id": metadata["datasetId"],
        "license": "CC0-1.0",
        "matches_public_archive_sha256": source_hashes,
        "rows": len(data),
        "api_model_matches": int(api_match.sum()),
        "train_prompt_replays": int(replay.sum()),
        "new_prompt_near_replay_ancestors": len(near_prompt),
        "exact_official_text_matches": int(exact_text.sum()),
        "near_official_text_matches": int(near_text.sum()),
        "quarantined_related_rows": int(ancestry_risk.sum()),
        "duplicate_text_rows": int(duplicate.sum()),
        "eligible_rows": int(valid.sum()),
        "eligible_ancestries": int(clean.ancestry.nunique()),
        "eligible_model_counts": clean.model.value_counts().sort_index().to_dict(),
        "screened_file_sha256": hashlib.sha256(
            (OUTPUT / "claude_screened.parquet").read_bytes()
        ).hexdigest(),
    }
    dest = Path("reports/v3_1a")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "claude_source_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
