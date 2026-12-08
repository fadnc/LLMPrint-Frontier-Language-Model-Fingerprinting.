"""External inventory, conservative provenance gates, and overlap audits."""

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from llmprint.constants import MODEL_TO_PROVIDER
from llmprint.data.official import read_passages

PUBLIC = "alisheryusufov/name-that-llm-13k-api-responses-with-provenance"
CLAUDE = "claude-extra 24k"
COMMUNITY = "extras-anonymous"


def normalized(text: str) -> str:
    """Canonicalize a copy for deduplication only."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def exact_model(value: str) -> str | None:
    """Normalize spelling and serving namespace while preserving version suffixes."""
    value = value.casefold().removeprefix("zhipu/")
    return value if value in MODEL_TO_PROVIDER else None


def overlaps(left: list[str], right: list[str], threshold: float = 0.86) -> np.ndarray:
    """Screen cross-source near duplicates using normalized character 4-grams."""
    vectorizer = HashingVectorizer(
        analyzer="char",
        ngram_range=(4, 4),
        n_features=2**20,
        alternate_sign=False,
        dtype=np.float32,
        lowercase=False,
    )
    other = vectorizer.transform(map(normalized, right)).T.tocsr()
    hits = np.zeros(len(left), dtype=bool)
    for start in range(0, len(left), 96):
        x = vectorizer.transform(map(normalized, left[start : start + 96]))
        similarity = (x @ other).tocsr()
        hits[start : start + x.shape[0]] = np.asarray(
            (similarity >= threshold).getnnz(axis=1) > 0
        )
    return hits


def inventory(data: Path, report: Path) -> None:
    """Describe each shipped representation without publishing passage text."""
    entries = []
    for path in sorted(data.rglob("*")):
        if not path.is_file() or path.suffix not in {
            ".csv",
            ".parquet",
            ".xlsx",
            ".txt",
            ".md",
            ".json",
        }:
            continue
        if path.is_relative_to(data / "processed"):
            continue
        reader = {".csv": pd.read_csv, ".parquet": pd.read_parquet}.get(path.suffix)
        if reader:
            tables = {"": reader(path)}
        elif path.suffix == ".xlsx":
            tables = pd.read_excel(path, sheet_name=None)
        else:
            tables = {"": None}
        for sheet, frame in tables.items():
            has_data = frame is not None
            entries.append(
                {
                    "path": path.as_posix(),
                    "sheet": sheet,
                    "bytes": path.stat().st_size,
                    "format": path.suffix[1:],
                    "records": len(frame) if has_data else None,
                    "columns": "|".join(frame.columns.astype(str)) if has_data else "",
                    "labels": "|".join(
                        sorted(frame.model.dropna().astype(str).unique())
                    )
                    if has_data and "model" in frame
                    else "",
                    "has_prompt_text": has_data and "prompt" in frame,
                    "has_prompt_id": has_data and "prompt_id" in frame,
                }
            )
    pd.DataFrame(entries).to_csv(report / "data_inventory.csv", index=False)


def harmonize(data: Path, reports: Path, public_verified: bool) -> dict:
    """Materialize candidate and quarantined inputs with provenance and reasons."""
    output = data / "processed/v2"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    inventory(data, reports)
    official = read_passages(data / "raw/train.csv", training=True).rename(
        columns={"id": "sample_id"}
    )
    official = official.assign(
        provider=official.model.map(MODEL_TO_PROVIDER),
        source="official",
        ancestry=official.prompt_id,
        eligibility_status="official",
        is_official=True,
    )
    a = pd.read_csv(
        data / "external" / COMMUNITY / "train.csv", dtype=str, keep_default_na=False
    )
    b = pd.read_parquet(data / "external" / CLAUDE / "claude_generations.parquet")
    a = a.assign(
        source=COMMUNITY,
        ancestry=a.ancestry_group_id,
        model_version=a.returned_model,
        prompt_text=a.prompt,
        license="CC BY 4.0",
        generation_parameters=a.requested_effort,
    )
    b = b.assign(
        source=CLAUDE,
        ancestry=b.prompt_id,
        model_version=b.api_model,
        prompt_text=b.prompt,
        license="CC0 (local claim)",
        generation_parameters=b.api_settings,
    )
    columns = [
        "id",
        "model",
        "text",
        "prompt_id",
        "prompt_text",
        "ancestry",
        "source",
        "model_version",
        "license",
        "generation_parameters",
    ]
    ext = pd.concat([a[columns], b[columns]], ignore_index=True).rename(
        columns={"id": "sample_id"}
    )
    ext["sample_id"] = ext.source + "/" + ext.sample_id
    ext["provider"] = ext.model.map(MODEL_TO_PROVIDER)
    ext["is_official"] = False
    ext["version_matches"] = ext.model_version.map(exact_model).eq(ext.model)
    side = ext.source.eq(COMMUNITY)
    ext["ancestry"] = ext.source + "/" + ext.ancestry
    ext["known_replay"] = pd.concat(
        [
            a.historical_research_role.str.contains(
                "replay|training prompts", case=False
            )
            | a.prompt_id.isin(official.prompt_id),
            b.prompt_type.eq("train_prompt_replay")
            | b.prompt_id.isin(official.prompt_id),
        ],
        ignore_index=True,
    )
    ext["provenance_ok"] = pd.concat(
        [
            a.evidence_tier.isin(["strict_native", "provider_attested"]),
            pd.Series(False, index=b.index),
        ],
        ignore_index=True,
    )
    normalized_text = ext.text.map(normalized)
    ext["exact_official"] = normalized_text.isin(set(official.text.map(normalized)))
    ext["duplicate_external"] = normalized_text.duplicated()
    exact_prompt = set(
        b.loc[b.prompt_type.eq("train_prompt_replay"), "prompt"].map(normalized)
    )
    unique_prompts = ext.prompt_text.drop_duplicates()
    prompt_screen = overlaps(unique_prompts.tolist(), list(exact_prompt), 0.78)
    ext["near_replay_prompt"] = ext.prompt_text.isin(unique_prompts[prompt_screen])
    ext["near_official_text"] = overlaps(ext.text.tolist(), official.text.tolist())
    risk = (
        ext.known_replay
        | ext.near_replay_prompt
        | ext.exact_official
        | ext.near_official_text
    )
    ext["related_to_official_risk"] = ext.ancestry.isin(ext.loc[risk, "ancestry"])
    ext["word_count"] = ext.text.str.split().str.len()
    ext["quality_ok"] = ext.word_count.between(40, 250) & ~ext.text.str.contains(
        "\ufffd", regex=False
    )
    ext["quality_score"] = ext.quality_ok.astype(float)
    ext["eligibility_status"] = np.select(
        [
            ~side | (not public_verified),
            ext.related_to_official_risk,
            ~ext.version_matches | ~ext.provenance_ok,
            ext.duplicate_external | ext.sample_id.duplicated() | ext.word_count.eq(0),
        ],
        [
            "unverified_public_distribution",
            "official_overlap_risk",
            "unverified_exact_model",
            "duplicate_or_empty",
        ],
        default="external_verified",
    )
    eligible = ext[ext.eligibility_status.eq("external_verified")].copy()
    official.to_parquet(output / "official.parquet", index=False)
    eligible.to_parquet(output / "external_verified.parquet", index=False)
    ext.iloc[:0].to_parquet(output / "auxiliary.parquet", index=False)
    ext[~ext.index.isin(eligible.index)].to_parquet(
        output / "quarantine.parquet", index=False
    )
    ext.groupby(["source", "eligibility_status"]).size().rename("rows").to_csv(
        reports / "data_eligibility.csv"
    )
    ext.groupby(["source", "model", "model_version", "license"]).size().rename(
        "rows"
    ).to_csv(reports / "data_provenance.csv")
    source_frame = pd.concat([official, ext], ignore_index=True)
    source_frame["words"] = source_frame.text.str.split().str.len()
    source_frame.groupby(["source", "model"]).words.agg(
        ["size", "min", "median", "max"]
    ).to_csv(reports / "source_model_coverage.csv")
    source_frame.groupby("source").words.agg(["size", "median", "mean", "std"]).to_csv(
        reports / "data_source_comparison.csv"
    )
    flags = [
        "known_replay",
        "near_replay_prompt",
        "exact_official",
        "near_official_text",
        "related_to_official_risk",
        "duplicate_external",
        "quality_ok",
        "version_matches",
        "provenance_ok",
    ]
    ext.groupby("source")[flags].sum().to_csv(reports / "overlap_counts.csv")
    manifest = {
        "official": len(official),
        "external_verified": len(eligible),
        "quarantined": len(ext) - len(eligible),
        "public_source": PUBLIC,
        "public_metadata_verified": public_verified,
        "threshold_text": 0.86,
        "threshold_replay_prompt": 0.78,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (reports / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
