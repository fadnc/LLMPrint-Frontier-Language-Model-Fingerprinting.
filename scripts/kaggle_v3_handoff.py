"""Review the scored V2.2 rollout and start V3 with a grouped error audit."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path("reports/kaggle")
STATE = REPORT / "deployment_state.json"


def ready(state):
    """Return true after the scored D/E sequence or a definitive scoring failure."""
    submissions = state["submissions"]
    d, e = (submissions.get(variant, {}) for variant in ("D", "E"))
    terminal = ("COMPLETE", "FAILED", "ERROR", "CANCEL")
    d_failed = not d.get("publicScore") and any(
        marker in d.get("status", "") for marker in terminal
    )
    e_finished = any(marker in e.get("status", "") for marker in terminal)
    return d_failed or (bool(d.get("publicScore")) and e_finished)


def run(state):
    scores = state["historical_scores"] | state["submissions"]
    scored = {
        name: float(row["publicScore"])
        for name, row in scores.items()
        if row.get("publicScore")
    }
    winner = max(scored, key=scored.get)
    local = pd.read_csv(REPORT / "variant_e_metrics.csv").set_index("variant")
    local = local.rename(index={"E_3": "E"})
    lines = [
        "# V2.2 rollout review and V3 handoff",
        "",
        "| Variant | Submission ID | Kaggle public score | Grouped OOF BA |",
        "|---|---|---:|---:|",
    ]
    for variant in ("V1", "A", "B", "C", "D", "E"):
        row = scores.get(variant, {})
        score = (
            f"{scored[variant]:.3f}"
            if variant in scored
            else row.get("status", "No submission")
        )
        oof = (
            f"{local.at[variant, 'balanced_accuracy']:.2%}"
            if variant in local.index
            else ""
        )
        lines.append(f"| {variant} | {row.get('ref', '')} | {score} | {oof} |")
    lines.extend(
        [
            "",
            (
                f"Best verified public score is **{scored[winner]:.3f}** (variant {winner}). "
                f"The 0.600 target gap is {max(0, 0.600 - scored[winner]):.3f}."
            ),
            "",
            (
                "B versus C tests the addition of the contrastive head. D versus C tests reranking "
                "with the contrastive head present, and E versus B tests it without that head. "
                "D versus E compares the two reranked ensembles at the same strength. "
                "Treat public scores as deployment observations and use the paired prompt-fold "
                "intervals for local uncertainty."
            ),
            "",
            "| Contrast | Public difference | Grouped OOF BA difference |",
            "|---|---:|---:|",
        ]
    )
    for candidate, baseline in (("C", "B"), ("D", "C"), ("E", "B"), ("D", "E")):
        public = (
            f"{scored[candidate] - scored[baseline]:+.3f}"
            if candidate in scored and baseline in scored
            else "Pending or unavailable"
        )
        grouped = (
            local.at[candidate, "balanced_accuracy"]
            - local.at[baseline, "balanced_accuracy"]
        )
        lines.append(f"| {candidate} minus {baseline} | {public} | {grouped:+.2%} |")
    (REPORT / "v2_2_rollout_review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # V3 kickoff. Test whether errors shared by all baselines are concentrated by prompt.
    train = pd.read_csv("data/raw/train.csv", dtype={"id": str, "prompt_id": str})
    folds = pd.read_csv("data/splits/grouped_folds.csv", dtype={"id": str})
    base = train.merge(folds[["id", "fold"]], on="id", validate="one_to_one")
    assert (
        len(base) == len(train) and base.groupby("prompt_id").fold.nunique().eq(1).all()
    )
    artifacts = Path("artifacts/v2/oof_predictions")
    for variant, file in (
        ("D", "rerank_extended_geometric_strength3.csv"),
        ("E", "deployment_E_3.csv"),
    ):
        pred = pd.read_csv(
            artifacts / file, usecols=["id", "fold", "prediction"], dtype={"id": str}
        )
        base = base.merge(
            pred.rename(columns={"prediction": variant}),
            on=["id", "fold"],
            validate="one_to_one",
        )
        assert len(base) == len(train)
        base[f"{variant}_correct"] = base[variant].eq(base.model)
    base["both_wrong"] = ~(base.D_correct | base.E_correct)
    base["characters"] = base.text.str.len()
    groups = base.groupby(["fold", "prompt_id"]).agg(
        rows=("id", "size"),
        median_chars=("characters", "median"),
        d_accuracy=("D_correct", "mean"),
        e_accuracy=("E_correct", "mean"),
        shared_error_rate=("both_wrong", "mean"),
    )
    output = Path("reports/v3")
    output.mkdir(parents=True, exist_ok=True)
    groups.to_csv(output / "prompt_error_baseline.csv")
    rng = np.random.default_rng(42)
    observed = float(groups.shared_error_rate.std(ddof=0))
    values = base.both_wrong.to_numpy()
    groups_by_row = pd.factorize(base.prompt_id)[0]
    counts = np.bincount(groups_by_row)
    shuffled = []
    for _ in range(1000):
        trial = values.copy()
        for fold in range(5):
            mask = base.fold.eq(fold).to_numpy()
            trial[mask] = rng.permutation(trial[mask])
        rates = np.bincount(groups_by_row, weights=trial) / counts
        shuffled.append(rates.std())
    p_value = (1 + np.sum(np.asarray(shuffled) >= observed)) / (1 + len(shuffled))
    (output / "kickoff.md").write_text(
        "# V3 kickoff\n\n"
        "Hypothesis: D and E share errors that concentrate on particular held-out prompts. "
        "We tested this on official grouped OOF predictions using a within-fold permutation "
        "of shared-error indicators, with 1,000 repetitions and seed 42. This measures "
        "clustering rather than attributing it to a prompt category.\n\n"
        f"Observed prompt-level shared-error dispersion was {observed:.3f}; "
        f"the permutation p-value was {p_value:.4f}. "
        f"The audit covered {len(base)} passages and {len(groups)} held-out prompts.\n\n"
        "The V3 baseline and follow-up experiments will use the five frozen prompt-grouped "
        "folds. Model selection uses grouped balanced accuracy and paired prompt intervals. "
        "Public scores are reserved for deployment comparisons.\n",
        encoding="utf-8",
    )
    print(
        f"Rollout reviewed. V3 grouped audit completed for {len(groups)} prompts.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while not ready(state := json.loads(STATE.read_text())):
        if not args.wait:
            raise SystemExit("D/E scoring has not reached a definitive outcome")
        time.sleep(60)
    run(state)
