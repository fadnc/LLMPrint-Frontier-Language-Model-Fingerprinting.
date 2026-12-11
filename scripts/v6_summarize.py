"""Build V6 evidence tables from completed, measured experiment outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS

REPORT = Path("reports/v6/training")
ENVIRONMENTS = ["original", "topic", "103", "271"]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORT / f"{name}.csv", dtype={"environment": str})


def save(name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(REPORT / f"{name}.csv", index=False)


def main() -> None:
    """Split authoritative results by experiment and apply the selection gates."""
    claude, layers = table("claude_results"), table("layers_results")
    providers, nested = table("providers_results"), table("nested_results")
    adapt = table("adaptation_results")
    ensemble = table("ensemble_results")
    baseline = table("baseline_metrics").set_index("environment")
    official = pd.read_csv("data/raw/train.csv", dtype={"id": str}).set_index("id")
    provider = np.array([PROVIDERS.index(MODEL_TO_PROVIDER[c]) for c in MODEL_LABELS])
    for env in ENVIRONMENTS:
        p = pd.read_csv(f"artifacts/v6/predictions/v5_{env}.csv", dtype={"id": str})
        y = pd.Index(MODEL_LABELS).get_indexer(official.loc[p.id, "model"])
        values = p[list(MODEL_LABELS)].to_numpy()
        for i in range(len(PROVIDERS)):
            classes = np.flatnonzero(provider == i)
            keep = np.isin(y, classes)
            baseline.loc[env, f"provider_conditional_{i}"] = balanced_accuracy_score(
                y[keep], classes[values[keep][:, classes].argmax(1)]
            )
    factor = claude.experiment.str.startswith("factor_")
    save(
        "data_scaling_results",
        claude[claude.experiment.str.startswith(("budget_", "repeat_"))],
    )
    save(
        "source_balancing_results",
        claude[claude.experiment.str.startswith("sampling_")],
    )
    save("claude_specialist_results", claude[factor])
    probe = layers.experiment.str.match(r"^(mean|cls)_\d+$")
    save("layer_probe_results", layers[probe])
    nested_provider = nested.experiment.eq("provider_calibrated")
    save("layer_fusion_results", pd.concat([layers[~probe], nested[~nested_provider]]))
    google = providers.experiment.str.startswith("google_")
    save("gemini_specialist_results", providers[google])
    save(
        "provider_correction_results",
        pd.concat([providers[~google], nested[nested_provider]]),
    )
    save("ablation_results", pd.concat([claude[factor], layers[~probe], adapt]))
    all_rows = pd.concat(
        [claude, layers, providers, nested, adapt, ensemble], ignore_index=True
    )
    save("robustness_results", all_rows)
    ranking = []
    for name, group in all_rows.groupby("experiment"):
        observed = group.set_index("environment").reindex(ENVIRONMENTS)
        delta = observed.delta
        complete = delta.notna().all()
        provider_delta = None
        if complete and "provider_conditional_0" in baseline.columns:
            keys = list(baseline.filter(like="provider_conditional_"))
            provider_delta = (
                (observed[keys] - baseline.loc[ENVIRONMENTS, keys]).min().min()
            )
        failures = []
        if not complete:
            failures.append("missing four-environment comparison")
        elif observed.at["original", "low"] <= 0:
            failures.append("original paired interval includes zero")
        if complete and delta.topic <= 0:
            failures.append("no topic benefit")
        if complete and delta[["103", "271"]].min() < -0.01:
            failures.append("fresh split loss exceeds one point")
        if provider_delta is not None and provider_delta < -0.02:
            failures.append("conditional provider loss exceeds two points")
        if (
            name == "claude_google"
            and observed.at["original", "versus_claude_low"] <= 0
        ):
            failures.append("paired interval versus Claude-only includes zero")
        ranking.append(
            {
                "experiment": name,
                **{
                    f"{env}_ba": observed.at[env, "balanced_accuracy"]
                    for env in ENVIRONMENTS
                },
                "original_delta": delta.original,
                "original_low": observed.at["original", "low"],
                "original_high": observed.at["original", "high"],
                "topic_delta": delta.topic,
                "worst_delta": delta.min() if complete else None,
                "worst_ba": observed.balanced_accuracy.min() if complete else None,
                "mean_ba": observed.balanced_accuracy.mean() if complete else None,
                "worst_provider_delta": provider_delta,
                "passes_metrics": not failures,
                "decision": "; ".join(failures) or "eligible for confirmation",
            }
        )
    candidates = pd.DataFrame(ranking).sort_values(
        ["passes_metrics", "worst_delta", "original_delta"], ascending=False
    )
    save("candidate_ranking", candidates)
    print(candidates.head(12).to_string(index=False))
    record = json.loads((REPORT / "execution_manifest.json").read_text())
    record["selection"] = {
        "evaluated_arms": len(candidates),
        "metric_passes": candidates.loc[
            candidates.passes_metrics, "experiment"
        ].tolist(),
        "source": "candidate_ranking.csv",
    }
    registry = [
        ("V6-E00", "V5 reproduction", "executed", "baseline_metrics.csv"),
        ("V6-E01", "Claude scaling", "executed", "data_scaling_results.csv"),
        ("V6-E02", "Claude sampling", "executed", "source_balancing_results.csv"),
        ("V6-E03", "Frozen LUSR", "executed", "layer_probe_results.csv"),
        ("V6-E04", "Layer fusion", "executed", "layer_fusion_results.csv"),
        ("V6-E05", "Claude factorial", "executed", "claude_specialist_results.csv"),
        ("V6-E06", "Gemini specialist", "executed", "gemini_specialist_results.csv"),
        ("V6-E07", "Representation adaptation", "executed", "adaptation_results.csv"),
        (
            "V6-E08",
            "Provider correction",
            "executed",
            "provider_correction_results.csv",
        ),
        ("V6-E09", "Robust candidate selection", "executed", "candidate_ranking.csv"),
        (
            "V6-E10",
            "Frozen candidate confirmation",
            "pending" if record["selection"]["metric_passes"] else "gates failed",
            "frozen_external_evaluation.json",
        ),
    ]
    save(
        "experiment_registry",
        pd.DataFrame(
            registry, columns=["experiment_id", "description", "status", "report"]
        ),
    )
    (REPORT / "execution_manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
