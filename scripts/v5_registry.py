"""Collect V5 run metadata without treating incomplete runs as evaluation results."""

import json
from pathlib import Path

import pandas as pd
from v5_baseline import OUTPUT

EXPERIMENTS = {
    "V5-E00": ("V4 replay and refits", "execution_manifest.json", "completed"),
    "V5-E01": ("Frozen encoder linear and MLP", "encoder_comparison.csv", "completed"),
    "V5-E02": ("DistilRoBERTa CE head", "training_head_0.csv", "screened_fold_0"),
    "V5-E03": (
        "DistilRoBERTa final layer",
        "training_unfreeze_0.csv",
        "screened_fold_0",
    ),
    "V5-E04": (
        "Rank-8 adapters on both backbones",
        "neural_ablation_results.csv",
        "screened_fold_0",
    ),
    "V5-E05": (
        "LUSR provider auxiliary",
        "training_lusr_provider_lora_0.csv",
        "screened_fold_0",
    ),
    "V5-E06": (
        "LUSR paired CE and contrastive factorial",
        "training_lusr_both_lora_0.csv",
        "screened_fold_0",
    ),
    "V5-E07": ("Soft provider specialists", "specialist_results.csv", "completed"),
    "V5-E08": ("Inner-selected pair models", "pairwise_results.csv", "completed"),
    "V5-E09": (
        "Top-two corrections and learned ranking",
        "candidate_ranking.csv",
        "completed",
    ),
    "V5-E10": (
        "Source mixing and neural adaptation controls",
        "neural_adaptation_results.csv",
        "completed",
    ),
    "V5-E11": ("Content perturbation stress", "content_sensitivity.csv", "stress_only"),
    "V5-E12": (
        "Fixed 20% geometric neural fusion",
        "neural_ablation_results.csv",
        "screened_fold_0",
    ),
}


def run():
    config = Path("configs/v5/training.yaml")
    registry = [
        {
            "id": experiment,
            "description": description,
            "status": status if (OUTPUT / report).is_file() else "pending",
            "report": report,
        }
        for experiment, (description, report, status) in EXPERIMENTS.items()
    ]
    pd.DataFrame(registry).to_csv(OUTPUT / "experiment_registry.csv", index=False)
    histories = []
    times = []
    for path in sorted(OUTPUT.glob("training_*.csv")):
        if path.stem == "training_metrics":
            continue
        history = pd.read_csv(path)
        history.insert(0, "run", path.stem.removeprefix("training_"))
        histories.append(history)
        last = history.iloc[-1]
        times.append(
            {
                "run": last["run"],
                "operation": "training_pilot",
                "rows": last["rows"],
                "wall_seconds": last["wall_seconds"],
                "peak_allocated_vram_bytes": history.peak_vram_bytes.max(),
                "max_sampled_rss_bytes": history.rss_bytes.max(),
                "config": config.as_posix(),
            }
        )
    pd.concat(histories, ignore_index=True).to_csv(
        OUTPUT / "training_metrics.csv", index=False
    )
    for key in (
        "external_runtime",
        "external_runtime_openai",
        "neural_adaptation_runtime",
    ):
        path = OUTPUT / f"{key}.json"
        if path.is_file():
            observed = json.loads(path.read_text())
            times.append(
                {
                    "run": key,
                    "operation": "training_and_encoding"
                    if key.startswith("neural")
                    else "cpu_inference",
                    "rows": observed.get("rows", observed.get("external_rows")),
                    "wall_seconds": observed["seconds"],
                }
            )
    for evidence in sorted(OUTPUT.glob("candidate_benchmark_*.json")):
        measured = json.loads(evidence.read_text())
        rows = measured["rows"]
        trace = Path(f"artifacts/v5/predictions/candidate_profile_{rows}.csv")
        values = pd.read_csv(trace) if trace.is_file() else None
        times.append(
            {
                "run": f"V5 {measured['device']} batch {rows}",
                "operation": "inference",
                "rows": rows,
                "wall_seconds": measured["wall_seconds"],
                "peak_allocated_vram_bytes": values.gpu_peak_allocated.max()
                if values is not None
                else None,
                "max_sampled_rss_bytes": values.peak_rss_bytes.max()
                if values is not None
                else None,
            }
        )
    pd.DataFrame(times).to_csv(OUTPUT / "runtime_benchmarks.csv", index=False)


if __name__ == "__main__":
    run()
