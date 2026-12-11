"""Build the auditable, row-level inventory in bounded chunks."""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from llmprint.constants import MODEL_TO_PROVIDER
from llmprint.v6.sources import (
    ARX,
    CLAUDE,
    COMMUNITY,
    EXTENDED,
    GOOGLE,
    KILUPY,
    LOCAL,
    MATCHED,
    POOL,
    PROXY,
    REPORT,
    ROOT,
    SEYIT,
    SYNTH,
    batches,
    config,
    digest,
    normalized,
    prompt_key,
    read_metadata,
    select_aux,
    source_files,
)

SCHEMA_COLUMNS = """record_id text model original_model_label provider served_model requested_model
api_route generation_source dataset_id dataset_version source_row_id source_url license prompt_text
prompt_id prompt_ancestry_id generation_timestamp temperature reasoning_configuration word_count
character_count text_sha256 normalized_text_sha256 provenance_tier eligibility_status rejection_reason
source_file also_in prompt_pool_key"""
COLUMNS = SCHEMA_COLUMNS.split()
SCHEMA = pa.schema(
    [
        (name, pa.int32() if name in {"word_count", "character_count"} else pa.string())
        for name in COLUMNS
    ]
)


def first(row, *names):
    return next(
        (str(row[name]) for name in names if row.get(name) not in ("", None)), None
    )


def exact(label, value, provider):
    if not value:
        return False
    prefixes = {
        "Anthropic": "anthropic",
        "OpenAI": "openai",
        "Google": "google",
        "ZAI": "z-ai",
    }
    return value == label or (
        provider in prefixes and value == f"{prefixes[provider]}/{label}"
    )


def prompt_tables():
    mapping = {}
    for source in (POOL, SEYIT, SYNTH, ARX, EXTENDED, KILUPY):
        filename = "prompts.parquet" if source == POOL else "prompts.csv"
        spec = select_aux(source, filename)
        if source == EXTENDED:
            spec = (Path("artifacts/v5/source-audit/prompts.csv"), None)
        for frame in batches(*spec) if spec else ():
            for r in frame.to_dict("records"):
                key = first(r, "prompt_canon", "prompt_id", "pid")
                text = first(r, "prompt_text", "prompt")
                if key and text:
                    mapping[source, key] = text
    return mapping


def finalize_row(row, source, filename, version, license_name, mapping, rules, screen):
    label = first(row, "model", "label")
    provider = MODEL_TO_PROVIDER.get(label)
    text = first(row, "text", "passage")
    if not text or not text.strip():
        return None
    original = first(row, "source_dataset") if source == POOL else source
    original = original or source
    served = first(
        row,
        "returned_model",
        "served_model_id",
        "served_model",
        "api_model",
        "gen_served_model",
    )
    requested = first(row, "requested_model_id", "requested_model")
    route = first(row, "provider_route", "api_route", "gen_route", "route")
    if source in {CLAUDE, SEYIT}:
        route = "anthropic-batch/messages"
    if source == MATCHED:
        route = (
            "claude_code_cli"
            if str(row.get("batch", "")).startswith("claude")
            else "openrouter"
        )
    if source == GOOGLE:
        route = "google"
    if source == KILUPY:
        route = "anthropic"
    if source == PROXY:
        route = "kaggle_proxy"
    if source == SYNTH:
        route = first(row, "provider")
    pk = (
        first(row, "prompt_canon")
        if source == POOL
        else first(row, "prompt_id", "pid", "prompt_group")
    )
    text_source = (
        POOL
        if source == MATCHED
        else SEYIT
        if source == PROXY and row.get("bank") == "sy"
        else EXTENDED
        if source == PROXY
        else source
    )
    prompt = first(row, "prompt", "prompt_text", "prompt_sent") or mapping.get(
        (text_source, pk)
    )
    ancestry = prompt_key(prompt) if prompt else None
    license_name = first(row, "source_license") if source == POOL else license_name
    words = len(text.split())
    lineage = (
        str(row.get("split", ""))
        + " "
        + str(row.get("prompt_type", ""))
        + " "
        + str(row.get("prompt_origin", ""))
    )
    flags = lambda name: str(row.get(name, "")).lower() in {"true", "1", "yes"}
    tier = "D"
    if provider and (
        "proxy" in (route or "").lower()
        or flags("flag_kb_proxy")
        or flags("flag_gemini37_routing_risk")
        or "unverified" in filename
    ):
        tier = "C"
    elif (
        provider
        and exact(label, served, provider)
        and (not requested or exact(label, requested, provider))
    ):
        tier = "A" if source not in {POOL, MATCHED, COMMUNITY} and route else "B"
    elif provider and source in rules["publisher_attested_without_returned"]:
        tier = "B"
    elif provider and (requested or served):
        tier = "C"

    failure = None
    if (
        flags("flag_train_prompt_regen")
        or flags("flag_near_train_prompt")
        or "train_regen" in lineage
        or "replay" in lineage
        or "reconstruct" in lineage
        or first(row, "source_prompt_id")
    ):
        failure = "official_prompt_replay_or_flag"
    elif provider is None:
        failure = "unsupported_or_missing_label"
    elif tier in {"C", "D"}:
        failure = "unverified_exact_identity"
    elif label == "gemini-3.7-flash":
        failure = "gemini37_served_snapshot_unresolved"
    elif not license_name or not any(
        x in license_name.upper() for x in ("CC BY", "CC-BY", "CC0", "CREATIVE COMMONS")
    ):
        failure = "original_license_unverified"
    elif provider not in rules["terms_cleared_for_classifier"]:
        failure = "provider_training_terms_pending_or_restrictive"
    elif source == POOL:
        failure = "aggregate_original_not_row_verified"
    elif source == MATCHED:
        failure = "claude_code_or_openrouter_route_terms_pending"
    elif source in {ARX, COMMUNITY}:
        failure = "intermediary_or_original_terms_pending"
    elif source == EXTENDED and (
        str(row.get("passes_funnel", "")).lower() != "true"
        or row.get("split") not in {"new", "new2"}
    ):
        failure = "publisher_quality_or_split"
    elif source == EXTENDED and route not in {
        r for routes in rules["direct_routes"].values() for r in routes
    }:
        failure = "direct_route_unverified"
    elif source == SYNTH and provider != "Anthropic":
        failure = "route_specific_provider_terms_pending"
    elif not ancestry:
        failure = "prompt_ancestry_unresolved"
    elif not screen["minimum_words"] <= words <= screen["maximum_words"]:
        failure = "passage_length_outside_screen"
    if label == "gemini-3.7-flash" and tier in {"A", "B"}:
        tier = "C"
    raw_id = first(row, "id", "gen_id")
    norm_hash = digest(normalized(text))
    return [
        digest(f"{source}\0{filename}\0{raw_id}\0{digest(text)}"),
        text,
        label if provider else None,
        label,
        provider,
        served,
        requested,
        route,
        original,
        source,
        version,
        raw_id,
        f"https://www.kaggle.com/datasets/{original}",
        license_name,
        prompt,
        pk,
        digest(ancestry) if ancestry else None,
        first(
            row,
            "generated_at_utc",
            "generated",
            "gen_date",
            "timestamp",
            "created",
            "created_at",
        ),
        first(row, "temperature"),
        first(
            row,
            "reasoning_setting",
            "requested_effort",
            "gen_reasoning_raw",
            "reasoning_configuration",
            "setting",
        ),
        words,
        len(text),
        digest(text),
        norm_hash,
        tier,
        "quarantine" if failure else "review",
        failure,
        first(row, "source_file") or filename,
        first(row, "also_in"),
        pk if text_source == POOL else None,
    ]


def run():
    registry, rules, screen = (
        config(k) for k in ("dataset_registry", "provenance_rules", "data_screening")
    )
    mapping = prompt_tables()
    target = ROOT / "screened"
    target.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest, inventory = [], []
    sources = registry["priority"] + registry["originals"] + registry["existing"]
    with pq.ParquetWriter(
        target / "inventory.parquet", SCHEMA, compression="zstd"
    ) as writer:
        for source in sources:
            info = read_metadata(source)
            license_name = next(
                (item["name"] for item in info.get("licenses", [])), None
            )
            if source == COMMUNITY:
                license_name = "CC BY 4.0"
            meta = ROOT / "metadata" / source.replace("/", "__") / "files.csv"
            dates = {}
            if meta.is_file():
                try:
                    dates = (
                        pd.read_csv(meta, encoding="utf-16")
                        .set_index("name")
                        .creationDate.to_dict()
                    )
                except (UnicodeError, ValueError, AttributeError, KeyError):
                    pass
            for path, member in source_files(source):
                filename = member or path.name
                labels, rows, materialized = Counter(), 0, 0
                version = {POOL: "20", EXTENDED: "15"}.get(source)
                for frame in batches(path, member, screen["batch_rows"]):
                    rows += len(frame)
                    columns = list(frame)
                    data = [
                        item
                        for row in frame.to_dict("records")
                        if (
                            item := finalize_row(
                                row,
                                source,
                                filename,
                                version,
                                license_name,
                                mapping,
                                rules,
                                screen,
                            )
                        )
                        is not None
                    ]
                    materialized += len(data)
                    labels.update(item[3] for item in data)
                    writer.write_table(
                        pa.Table.from_pylist(
                            [dict(zip(COLUMNS, row, strict=True)) for row in data],
                            schema=SCHEMA,
                        )
                    )
                sha = digest(path)
                inventory.append(
                    {
                        "dataset_id": source,
                        "file": filename,
                        "rows": rows,
                        "nonempty_rows": materialized,
                        "column_names": json.dumps(columns),
                        "class_counts": json.dumps(
                            {str(k): v for k, v in labels.items()}
                        ),
                        "cache_reused": source in LOCAL,
                        "published_file_timestamp": dates.get(filename),
                    }
                )
                manifest.append(
                    {
                        "dataset_id": source,
                        "source_url": f"https://www.kaggle.com/datasets/{source}",
                        "publisher": source.split("/")[0],
                        "version": version,
                        "published_file_timestamp": dates.get(filename),
                        "observed_at": datetime.now(UTC).isoformat(),
                        "file": filename,
                        "container": path.as_posix(),
                        "container_sha256": sha,
                        "container_bytes": path.stat().st_size,
                        "format": Path(filename).suffix[1:],
                        "license": license_name,
                        "rows": rows,
                        "cache_reused": source in LOCAL,
                    }
                )
                print(source, filename, rows, flush=True)
            if not source_files(source):
                inventory.append(
                    {
                        "dataset_id": source,
                        "file": None,
                        "rows": None,
                        "nonempty_rows": None,
                    }
                )
    (REPORT / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    pd.DataFrame(inventory).to_csv(REPORT / "dataset_inventory.csv", index=False)


if __name__ == "__main__":
    run()
