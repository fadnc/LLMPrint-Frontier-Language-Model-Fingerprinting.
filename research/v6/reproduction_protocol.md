# V6 public-pipeline reproduction protocol

## Tracks

- **V6-R:** reproduce the third-party reader/likelihood pipeline, with public claims reported separately.
- **V6-H:** evaluate verified components against cross-fitted V5 predictions.
- **V6-G:** explore small open-model likelihood proxies as original LLMPrint research.

## Evaluation rules

Official comparisons use the archived five shuffled `StratifiedGroupKFold` splits grouped by `prompt_id`. All scaling, calibration, feature selection and fusion are fitted within each training fold. External prompt ancestry is excluded at its ancestry level. Locked labels are not read until the frozen-candidate confirmation step. Conditional sibling metrics are explicitly separated from 18-class metrics.

The PB115 files are aligned to official IDs row by row. Their 61 raw numeric features can be reused as input, but every classifier and scaler is trained inside each validation fold. No public reader predictions are called OOF unless the checkpoint's training fold and exclusions can be independently verified.

## Component execution modes

1. `diagnostic`: inspect metadata, checksums, paths and small sampled inputs; no placeholders are valid model results.
2. `reader_only`: call the real configured readers and save per-reader probabilities.
3. `likelihood_only`: score an explicitly supplied passage set and save feature rows.
4. `full_pipeline`: compose genuine reader, likelihood, calibration and decision stages.

The public notebook's own `FAST_COMMIT` preview is not a reproduction mode. Any reproduction notebook must select an explicit mode and run the same inference implementation for visible and hidden test sizes.

## Deployment gate

Before a competition notebook is eligible: reconcile every artifact/version and file hash, review licenses and training provenance, validate offline inference, test dynamic input sizes, verify the two-column `id, model` Parquet output and obtain an actual hidden rerun score. A three-row interactive preview is not sufficient.
