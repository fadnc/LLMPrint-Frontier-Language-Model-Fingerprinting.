"""Compare new and historical lockboxes using prompt metadata alone."""

import json
from pathlib import Path

import pandas as pd
import yaml
from build_v6_corpus import near_pairs

from llmprint.v6.sources import prompt_key


def run() -> None:
    """Reuse the acquisition threshold before opening any lockbox labels."""
    root = Path("artifacts/v5/source-audit")
    keys = set()
    for name in ("claude", "openai"):
        keys.update(
            pd.read_parquet(
                root / f"{name}_conditional_eval.parquet", columns=["prompt_id"]
            ).prompt_id
        )
    prior = pd.read_csv(root / "prompts.csv", usecols=["prompt_id", "prompt"])
    old = sorted(
        {
            prompt_key(p)
            for p in prior.loc[prior.prompt_id.isin(keys), "prompt"].dropna()
        }
    )
    lock = pd.read_parquet(
        "data/external/v6/canonical/independent_evaluation.parquet",
        columns=["prompt_text", "prompt_ancestry_id"],
    )
    new = sorted({prompt_key(p) for p in lock.prompt_text.dropna()})
    config = yaml.safe_load(Path("configs/v6/data_screening.yaml").read_text())
    threshold = config["prompt_near_cosine"]
    hits = list(near_pairs(new, old, threshold))
    evidence = {
        "current_unique_prompts": len(new),
        "previous_unique_prompts": len(old),
        "exact_prompt_matches": len(set(new) & set(old)),
        "near_prompt_pairs": len(hits),
        "cosine_threshold": threshold,
        "ancestry_groups": lock.prompt_ancestry_id.nunique(),
        "labels_read": False,
    }
    Path("reports/v6/training/lock_lineage.json").write_text(
        json.dumps(evidence, indent=2)
    )
    print(evidence, flush=True)


if __name__ == "__main__":
    run()
