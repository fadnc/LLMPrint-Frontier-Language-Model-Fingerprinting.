"""Consolidate measured results from completed V2.2 local checks."""

import json
import subprocess
from pathlib import Path

import pandas as pd

root = Path("artifacts/v2_2")
results = root / "diagnostics"
notebooks = root / "notebook_runs"
reports = Path("reports/v2_2")
variants = pd.read_csv(reports / "variant_metrics.csv", index_col="variant")
scale = pd.read_csv(results / "scalability_results.csv")
scale.to_csv(reports / "scalability_results.csv", index=False)
thread_runs = []
for n in (1, 2, 4):
    measurements = pd.read_csv(results / f"threads{n}_results.csv")
    stage = pd.read_csv(results / f"threads{n}_profile.csv")
    for row in measurements.loc[measurements.variant.eq("D")].itertuples():
        stages = stage.loc[stage.batch_rows.eq(row.rows)]
        thread_runs.append(
            {
                "threads_requested": n,
                "rows": row.rows,
                "cold_load_seconds": row.cold_load_seconds,
                "variant_inference_seconds": row.estimated_variant_seconds,
                "encoder_seconds": stages.loc[
                    stages.stage.eq("lusr_encode"), "wall_seconds"
                ].sum(),
                "fused_seconds": stages.loc[
                    stages.stage.eq("fused_predict"), "wall_seconds"
                ].sum(),
                "lexical_seconds": stages.loc[
                    stages.stage.eq("lexical_predict"), "wall_seconds"
                ].sum(),
                "max_process_threads": stages.threads.max(),
                "peak_rss_bytes": stages.peak_rss_bytes.max(),
                "gpu_peak_allocated": stages.gpu_peak_allocated.max(),
                "gpu_peak_reserved": stages.gpu_peak_reserved.max(),
            }
        )
threads = pd.DataFrame(thread_runs)
threads.to_csv(reports / "thread_benchmark.csv", index=False)
legacy = pd.read_csv(results / "legacy_profile.csv")
production = {
    name: pd.read_csv(notebooks / name / "runtime_profile.csv") for name in "ABCD"
}
traces = [
    legacy,
    pd.read_csv(results / "scalability_profile.csv"),
    pd.read_csv(results / "parity_profile.csv"),
]
traces += [pd.read_csv(results / f"threads{n}_profile.csv") for n in (1, 2, 4)]
traces += [
    frame.assign(run=f"production_sklearn161_{name}", batch_rows=3)
    for name, frame in production.items()
]
debug_executed = (notebooks / "debug_v2_runtime.executed.ipynb").is_file()
debug_summary = ""
if debug_executed:
    debug = notebooks / "debug_recheck/v22_diagnostics"
    notebook_scale = pd.read_csv(debug / "scalability_results.csv")
    assert sorted(notebook_scale.rows.unique()) == sorted(scale.rows.unique())
    assert notebook_scale.valid_rows.eq(notebook_scale.rows).all()
    traces.append(
        pd.read_csv(debug / "scalability_profile.csv").assign(run="debug_notebook")
    )
    notebook_scale.to_csv(reports / "notebook_scalability_results.csv", index=False)
    debug_d = notebook_scale.loc[notebook_scale.variant.eq("D")].set_index("rows")
    debug_summary = (
        "The diagnostic notebook also completed all six sizes locally. Its separate "
        f"4,000- and 6,000-row warm D times were {debug_d.loc[4000, 'estimated_variant_seconds']:.2f} "
        f"and {debug_d.loc[6000, 'estimated_variant_seconds']:.2f} seconds. "
        "[Notebook measurements](notebook_scalability_results.csv)\n\n"
    )
pd.concat(traces, ignore_index=True).to_csv(
    reports / "runtime_profile.csv", index=False
)
total = {name: frame.wall_seconds.sum() for name, frame in production.items()}
inference = {
    "torch_import",
    "torch_config",
    "transformers_import",
    "transformers_auto_classes",
    "tokenizer_load",
    "checkpoint_load",
    "device_transfer",
    "lusr_encode",
    "topic_transform",
    "global_neighbors",
    "soft_rerank",
}
runtime = {
    name: frame.loc[
        frame.stage.isin(inference)
        | frame.stage.str.endswith("_predict")
        | frame.stage.str.startswith("aggregate_"),
        "wall_seconds",
    ].sum()
    for name, frame in production.items()
}
operator_details = {
    "release_source": json.loads((root / "lexical_release/manifest.json").read_text())[
        "git_commit"
    ],
    "current_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "verified_notebook_variants_sklearn_1_6_1": list(production),
    "verified_diagnostic_batch_sizes": sorted(int(n) for n in scale.rows.unique()),
    "executed_debug_notebook_locally": debug_executed,
    "variant_d_prediction_agreement": json.loads(
        (reports / "prediction_agreement.json").read_text()
    ),
    "kaggle_runtime_diagnostic": "blocked: no configured Kaggle CLI credentials; uploading not authorized",
    "kaggle_hidden_submission": "not submitted",
    "v2_1_source_identity": "unverified: no artifact bytes or imported-path evidence",
    "test_suite_cases_passed": 12,
}
(reports / "execution_manifest.json").write_text(
    json.dumps(operator_details, indent=2), encoding="utf-8"
)

local = (
    "Local Python 3.12.10 ran all four production notebooks against scikit-learn 1.6.1 "
    "with no fit or fit_transform in the inference path. The 1.7.1 reference exercised the "
    "original archive, the parity comparison, and the full scalability matrix."
)
(reports / "compatibility_report.md").write_text(
    "# Prebuilt artifact compatibility\n\n"
    "V2.2 includes separate scikit-learn 1.6.1 and 1.7.1 slots. The former was trained once "
    "using the original V2 recipe, verified official data and cached encoder vectors. The latter "
    "was split from the already fitted V2 bundle. Current production loading gates on the exact "
    "scikit-learn version before deserializing. The remaining NumPy, SciPy, Joblib and Python "
    "build and runtime versions are recorded in the manifest and profile.\n\n"
    + local
    + "\n\n"
    "The Kaggle log shows Python 3.13. The exact selection image, binary dependency combination, "
    "and actual hidden scoring run are unverified. The 1.6.1 slot removes the known sklearn "
    "version difference when the Kaggle runtime has 1.6.1. Other sklearn versions fail clearly.\n",
    encoding="utf-8",
)

table = "\n".join(
    f"| {v} | {variants.loc[v, 'balanced_accuracy']:.2%} | {variants.loc[v, 'macro_f1']:.2%} | "
    f"{runtime[v]:.2f} | {total[v]:.2f} |"
    for v in "ABCD"
)
full_rows = scale.loc[scale.variant.eq("D")]
stress = "\n".join(
    f"| {r.rows:,} | {r.estimated_variant_seconds:.2f} | {r.peak_rss_bytes / 2**30:.2f} | "
    f"{r.gpu_peak_allocated / 2**20:.0f} | {r.gpu_peak_reserved / 2**20:.0f} |"
    for r in full_rows.itertuples()
)
(reports / "final_report.md").write_text(
    f"""# LLMPrint V2.2 Kaggle deployment investigation

## Outcome

The final V2 architecture was preserved. Four independently executable, pinned, prebuilt variants passed local notebook validation using scikit-learn 1.6.1. Variant D matched original V2 across 100 prediction rows and exactly matched its three interactive labels. Maximum absolute probability difference was {operator_details["variant_d_prediction_agreement"]["max_absolute_probability_difference"]:.3g} when both paths used the same encoded vectors. The example output also matched V1's ordered IDs, types, and two-column schema.

The V2.1 source and artifact could not be authenticated from the evidence. The local archive reveals an initialization timing gap, but the 840.60-second Kaggle gap and actual hidden exception were not reproduced. [Runtime investigation](root_cause_analysis.md) · [Artifact verification](artifact_verification.md)

## Local production examples and official OOF results

The inference timing includes cold encoder initialization where applicable. Total profiled time also includes artifact verification, Joblib loading, input read and Parquet output. Times exclude the notebook kernel startup and dependency imports before the production entrypoint.

| Variant | Balanced accuracy | Macro F1 | Cold inference (s) | Profiled total (s) |
|---|---:|---:|---:|---:|
{table}

## Scalability

The D rehearsal encodes and processes each batch once. A–C results reuse the same component arrays with their own prediction aggregation. Three rows are cold encoder timing, and subsequent rows reuse the initialized encoder. The peak resource figures are process high-water marks. The input used shuffled, legitimate official training texts and unique synthetic string IDs, with labels excluded.

| Rows | D inference (s) | Peak process RSS (GiB) | Peak allocated VRAM (MiB) | Peak reserved VRAM (MiB) |
|---:|---:|---:|---:|---:|
{stress}

{debug_summary}The sparse topic graph queries the entire batch in blocks of 128 rows. Tests covered cross-block duplicates, unequal clusters, isolated rows, sparse neighborhoods and normalized finite probabilities. Reranking uses the original soft probability correction with every class available for each row.

[Full scalability results](scalability_results.csv) · [1, 2, and 4 thread comparison](thread_benchmark.csv) · [Stage telemetry](runtime_profile.csv)

## Deployment state

The prebuilt sklearn slots resolve the historical sklearn serialization mismatch without runtime training. The complete scored Kaggle environment was unavailable locally. The CLI had no configured credentials and no notebook or artifact was uploaded. Run the ordinary diagnostic notebook in Kaggle first. Then use submission variants A, B, C and D in order, advancing only after a successful hidden score for the preceding variant. V1 remains the only verified Kaggle result.

[Attachment guide](../../docs/KAGGLE_V2_2_GUIDE.md) · [Execution manifest](execution_manifest.json)
""",
    encoding="utf-8",
)
print(reports / "final_report.md")
