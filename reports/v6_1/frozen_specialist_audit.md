# Frozen V6 Claude + Google specialist audit

## Frozen release identity

The evaluated candidate is the pre-existing `claude_google` release, not a model selected after opening the external lockbox. Its frozen recipe uses the pinned LUSR encoder, one forward pass, masked-mean pooling at hidden layers 6 and 12 (768 values each), a 64-hidden-unit GELU Claude head (seed 117, 0.30 conditional mix), and a regularized Gemini 3.6/3.8 binary head on layer 6 (C=0.12). Google correction reallocates only 30% of the existing 3.6/3.8 mass; it leaves Gemini 3.1 Pro Preview and Gemini 3.7 Flash untouched.

- Head: `artifacts/v6/specialists/factor_D.npz`, SHA-256 `ca35d05a2ea6c9d1d3e78b04ff27699294a568146461e5c45d03425e68b54e05`.
- Training corpus: `data/external/v6/canonical/publisher_attested.parquet`, SHA-256 `b1ff51cda598e6487bffdf0a50d0496952d1134c69532021a192d866e9b4612f`.
- Frozen record names research commit `c07167f1b6e2d16e29fe1beb334cb1bd53ae8fb1`, seed 117, 21,754 records. It has no PB115 dependency.
- Exact 18-class order and the five Claude conditional order are in `frozen_specialist_audit.json`.

## Local evaluation

All local values below are full 18-class metrics over the official corpus except the specifically marked external cohort. This is historical reuse of official labels for model development, not an independent holdout.

| Environment | V5 BA | Frozen candidate BA | Difference | Prompt-group paired interval |
|---|---:|---:|---:|---:|
| Original grouped OOF | 42.97% | 44.75% | +1.78 pp | +0.89 to +2.63 pp |
| Topic held out | 39.56% | 41.68% | +2.12 pp | +1.26 to +2.98 pp |
| Grouped seed 103 | 42.30% | 43.60% | +1.30 pp | +0.45 to +2.11 pp |
| Grouped seed 271 | 42.63% | 44.90% | +2.26 pp | +1.37 to +3.12 pp |

Original grouped macro F1 was 44.26% vs 42.24%; log loss 1.7134 vs 1.7354; Brier score 0.7265 vs 0.7350. Ten-bin ECE was 15.09% vs 13.80%, a calibration regression. Provider accuracy remained 75.32%; top-three accuracy was 76.07% vs 75.66%. Per-class recall deltas are in `frozen_specialist_class_recall.csv`.

On the one-time locked Tier B Claude-only cohort (300 passages, 60 per class, 60 prompt ancestries), the frozen candidate scored 55.00% conditional balanced accuracy vs 48.67% for V5; paired prompt bootstrap interval +2.00 to +10.67 pp. This is five-class conditional attribution, not competition-wide accuracy. The cohort was opened only after freeze and is not used for tuning now.

Prediction order/reversal change was at floating-point noise. CUDA singleton-vs-batched probability difference reached 3.54e-4; CPU reached 2.74e-7. CPU and GPU 3-row argmax agreed, and maximum absolute probability difference was 3.98e-4. No 4k/6k CPU rehearsal was run. CUDA full pipeline completed 3, 100, 1,000, 4,000 and 6,000 rows; times and memory are in `extraction_benchmarks.csv`.

## Eligibility and promotion status

The frozen artifact uses the audited Tier A publisher-attested training export with source attribution included in its deployment manifest. The lockbox is Tier B and remains an external conditional check. No PB115 model or feature is attached. Kaggle accepts freely and publicly available external data/pretrained models and requires internet off, a Parquet output, and completion within nine hours; source-level terms still apply. The exact candidate passed the private 100-row CPU diagnostic and produced valid Parquet. Its production notebook preview completed only on three visible examples, so full hidden-scoring scale/runtime remains unverified. This is a **diagnostically qualified candidate**, not yet a verified competition replacement. V5 remains the production champion at public BA 0.409.

