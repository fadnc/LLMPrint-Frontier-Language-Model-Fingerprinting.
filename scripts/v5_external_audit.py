"""Freeze a separately sourced, direct-provider conditional evaluation subset."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from v5_baseline import digest

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER

ROOT = Path("artifacts/v5/source-audit")
CLASSES = [name for name in MODEL_LABELS if MODEL_TO_PROVIDER[name] == "Anthropic"]


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def near_reference(
    query: pd.Series, reference: pd.Series, threshold: float
) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(4, 4), min_df=2, dtype=np.float32
    )
    matrix = vectorizer.fit_transform(reference)
    queries = vectorizer.transform(query)
    return np.concatenate(
        [
            (queries[i : i + 64] @ matrix.T).max(axis=1).toarray().ravel() >= threshold
            for i in range(0, len(query), 64)
        ]
    )


COHORTS = {
    "claude": ("anthropic", CLASSES, "external_source_manifest.json", ""),
    "openai": (
        "openai",
        [
            name
            for name in MODEL_LABELS
            if MODEL_TO_PROVIDER[name] == "OpenAI" and name != "gpt-5.5"
        ],
        "external_openai_manifest.json",
        "_openai",
    ),
}


def run(cohort: str = "claude") -> None:
    route, classes, manifest, _ = COHORTS[cohort]
    cfg = yaml.safe_load(Path("configs/v5/data.yaml").read_text())[
        "external_evaluation"
    ]
    passages = pd.read_csv(ROOT / "passages.csv", low_memory=False)
    official = pd.read_csv("data/raw/train.csv")
    local = pd.read_parquet("artifacts/v3_1a/claude_screened.parquet")
    eligible = passages[
        passages["split"].isin(cfg["eligible_splits"])
        & passages.provider_route.eq(route)
        & passages.model.isin(classes)
        & passages.model.eq(passages.requested_model_id)
        & passages.model.eq(passages.served_model_id)
        & passages.passes_funnel.eq(True)
        & passages.source_prompt_id.isna()
    ].copy()
    generation_rows = len(eligible)
    prompts = (
        passages[passages["split"].str.startswith("train_regen")]
        .prompt_sent.dropna()
        .drop_duplicates()
    )
    raw_claude = pd.read_csv(
        "data/external/claude-extra 24k/claude_generations.csv", usecols=["prompt"]
    )
    prompts = pd.concat([prompts, raw_claude.prompt.dropna().drop_duplicates()])
    query_prompts = eligible.groupby("prompt_id").prompt_sent.first().map(normalized)
    normalized_prompts = prompts.map(normalized)
    prompt_matches = query_prompts.isin(normalized_prompts) | near_reference(
        query_prompts, normalized_prompts, cfg["prompt_cosine_threshold"]
    )
    references = pd.concat([official.text, local.text], ignore_index=True).map(
        normalized
    )
    responses = eligible.text.map(normalized)
    duplicate = responses.isin(references) | near_reference(
        responses, references, cfg["response_cosine_threshold"]
    )
    rejected = set(query_prompts.index[prompt_matches]) | set(
        eligible.loc[duplicate, "prompt_id"]
    )
    eligible = eligible[~eligible.prompt_id.isin(rejected)]
    eligible = eligible.sort_values(["prompt_id", "model", "id"]).drop_duplicates(
        ["prompt_id", "model"]
    )
    complete = eligible.groupby("prompt_id").model.nunique()
    groups = complete[complete.eq(len(classes))].index
    chosen = np.random.default_rng(cfg["sample_seed"]).choice(
        groups, size=min(cfg["complete_groups"], len(groups)), replace=False
    )
    frozen = eligible[eligible.prompt_id.isin(chosen)].copy()
    if len(frozen) < 100:
        raise ValueError("Insufficient screened cohort group coverage")
    freeze = ROOT / f"{cohort}_conditional_eval.parquet"
    frozen[["id", "prompt_id", "model", "text"]].to_parquet(freeze, index=False)
    summary = {
        "source": "https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset",
        "license": "CC BY 4.0",
        "files": {
            name: digest(ROOT / name)
            for name in (
                "README.md",
                "passages.csv",
                "prompts.csv",
                "provenance_summary.json",
            )
        },
        "candidate_rows_before_overlap_screen": generation_rows,
        "prompt_overlap_hits": int(prompt_matches.sum()),
        "response_overlap_hits": int(duplicate.sum()),
        "removed_prompt_groups": len(rejected),
        "complete_screened_groups": len(groups),
        "frozen_prompts": len(chosen),
        "frozen_rows": len(frozen),
        "class_counts": frozen.model.value_counts().to_dict(),
        "generation_date_range_utc": [
            frozen.generated_at_utc.min(),
            frozen.generated_at_utc.max(),
        ],
        "frozen_sha256": digest(freeze),
    }
    (Path("reports/v5") / manifest).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, default="claude")
    run(parser.parse_args().cohort)
