"""Official inputs, audit, and prompt-grouped validation."""

import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from llmprint.constants import MODEL_LABELS, TEST_COLUMNS, TRAIN_COLUMNS


def read_passages(path: Path, training: bool = False) -> pd.DataFrame:
    """Read UTF-8 passages with identifiers and formatting preserved."""
    columns = TRAIN_COLUMNS if training else TEST_COLUMNS
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame = frame.loc[:, list(columns)]
    if frame.empty or frame.apply(lambda col: col.str.strip().eq("").any()).any():
        raise ValueError(f"{path}: empty dataset or required values")
    if frame.id.duplicated().any():
        raise ValueError(f"{path}: duplicate IDs")
    if training and set(frame.model) != set(MODEL_LABELS):
        raise ValueError(f"{path}: label coverage differs from official taxonomy")
    return frame


def grouped_folds(frame: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Return one fold per row after verifying class and prompt coverage."""
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    assignments = np.full(len(frame), -1)
    for fold, (train, valid) in enumerate(
        splits.split(frame, frame.model, groups=frame.prompt_id)
    ):
        if set(frame.prompt_id.iloc[train]) & set(frame.prompt_id.iloc[valid]):
            raise ValueError("Prompt leakage")
        if any(
            set(frame.model.iloc[idx]) != set(MODEL_LABELS) for idx in (train, valid)
        ):
            raise ValueError(f"Missing class in fold {fold}")
        if np.any(assignments[valid] != -1):
            raise ValueError("Repeated validation rows")
        assignments[valid] = fold
    if np.any(assignments == -1):
        raise ValueError("Incomplete fold assignments")
    return assignments


def save_folds(path: Path, table_dir: Path, seed: int = 42) -> np.ndarray:
    """Write assignments and per-class fold coverage."""
    frame = read_passages(path, training=True)
    folds = grouped_folds(frame, seed)
    split_dir = Path("data/splits")
    split_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    frame[["id", "prompt_id", "model"]].assign(fold=folds).to_csv(
        split_dir / "grouped_folds.csv", index=False
    )
    counts = pd.crosstab(folds, frame.model).reindex(columns=MODEL_LABELS)
    counts["rows"] = counts.sum(axis=1)
    counts["prompts"] = frame.groupby(folds).prompt_id.nunique()
    counts.index.name = "fold"
    counts.to_csv(table_dir / "fold_statistics.csv")
    (table_dir.parent / "validation_report.md").write_text(
        f"# Grouped validation\n\nFive shuffled stratified group folds, seed {seed}. "
        "All classes occur in training and validation for each fold. Prompt overlap "
        "is zero, and every row is assigned once. See tables/fold_statistics.csv.\n\n"
        f"Training file SHA-256 `{sha256(path.read_bytes()).hexdigest()}`.\n",
        encoding="utf-8",
    )
    return folds


def audit(data_dir: Path, report_dir: Path = Path("reports")) -> dict:
    """Measure dataset integrity and flag possible shortcuts for inspection."""
    train_path = data_dir / "train.csv"
    frame = read_passages(train_path, training=True)
    test = read_passages(data_dir / "test.csv")
    sample = pd.read_parquet(data_dir / "sample_submission.parquet")
    if list(sample) != ["id", "model"] or list(sample.id.astype(str)) != list(test.id):
        raise ValueError("Sample submission schema or IDs differ from interactive test")
    tables = report_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    coverage = pd.crosstab(frame.prompt_id, frame.model).reindex(columns=MODEL_LABELS)
    coverage.to_csv(tables / "prompt_model_coverage.csv")
    frame.model.value_counts().reindex(MODEL_LABELS).rename("rows").to_csv(
        tables / "class_distribution.csv"
    )
    names = re.compile(
        r"(?i)\b(?:chatgpt|openai|anthropic|google|deepmind|gemini|claude|qwen|moonshot|"
        + "|".join(map(re.escape, MODEL_LABELS))
        + r")\b"
    )
    quality = frame[["id", "prompt_id", "model"]].assign(
        words=frame.text.str.split().str.len(),
        replacement_character=frame.text.str.contains("\ufffd", regex=False),
        model_or_provider_mention=frame.text.map(
            lambda value: bool(names.search(value))
        ),
        control_character=frame.text.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f]"),
    )
    quality.to_csv(tables / "data_quality_issues.csv", index=False)
    vectors = TfidfVectorizer(
        analyzer="char", ngram_range=(4, 4), min_df=2
    ).fit_transform(frame.text)
    pairs = []
    for start in range(0, len(frame), 128):
        sims = (vectors[start : start + 128] @ vectors.T).tocoo()
        for i, j, score in zip(sims.row + start, sims.col, sims.data):
            if i < j and score >= 0.90:
                pairs.append(
                    (
                        frame.id.iat[i],
                        frame.id.iat[j],
                        float(score),
                        frame.prompt_id.iat[i] == frame.prompt_id.iat[j],
                        frame.text.iat[i] == frame.text.iat[j],
                    )
                )
    pd.DataFrame(
        pairs, columns=["id_a", "id_b", "cosine", "same_prompt", "exact"]
    ).to_csv(tables / "duplicate_analysis.csv", index=False)
    summary = {
        "training_rows": len(frame),
        "interactive_test_rows": len(test),
        "prompts": frame.prompt_id.nunique(),
        "classes": frame.model.nunique(),
        "missing_required_values": 0,
        "duplicate_ids": 0,
        "exact_duplicate_rows": int(frame.text.duplicated().sum()),
        "near_duplicate_pairs": len(pairs),
        "cross_prompt_near_duplicate_pairs": sum(not pair[3] for pair in pairs),
        "missing_prompt_model_cells": int((coverage == 0).sum().sum()),
        "repeated_prompt_model_cells": int((coverage > 1).sum().sum()),
        "min_words": int(quality.words.min()),
        "median_words": float(quality.words.median()),
        "max_words": int(quality.words.max()),
        "model_or_provider_mentions": int(quality.model_or_provider_mention.sum()),
        "unicode_replacement_rows": int(quality.replacement_character.sum()),
        "control_character_rows": int(quality.control_character.sum()),
    }
    pd.Series(summary, name="value").rename_axis("metric").to_csv(
        tables / "dataset_summary.csv"
    )
    (report_dir / "dataset_audit.md").write_text(
        "# Official dataset audit\n\n"
        + "\n".join(
            f"- {key.replace('_', ' ')} — {value}" for key, value in summary.items()
        )
        + "\n\nNear duplicates use character 4-gram cosine ≥ 0.90. Name mentions include "
        "incidental references and require manual interpretation. Text is kept intact.\n",
        encoding="utf-8",
    )
    return summary
