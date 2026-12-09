# LLMPrint V2.2 Kaggle deployment investigation

## Outcome

The final V2 architecture was preserved. Four independently executable, pinned, prebuilt variants passed local notebook validation using scikit-learn 1.6.1. Variant D matched original V2 across 100 prediction rows and exactly matched its three interactive labels. Maximum absolute probability difference was 3.33e-16 when both paths used the same encoded vectors. The example output also matched V1's ordered IDs, types, and two-column schema.

The V2.1 source and artifact could not be authenticated from the evidence. The local archive reveals an initialization timing gap, but the 840.60-second Kaggle gap and actual hidden exception were not reproduced. [Runtime investigation](root_cause_analysis.md) · [Artifact verification](artifact_verification.md)

## Local production examples and official OOF results

The inference timing includes cold encoder initialization where applicable. Total profiled time also includes artifact verification, Joblib loading, input read and Parquet output. Times exclude the notebook kernel startup and dependency imports before the production entrypoint.

| Variant | Balanced accuracy | Macro F1 | Cold inference (s) | Profiled total (s) |
|---|---:|---:|---:|---:|
| A | 37.38% | 36.73% | 0.05 | 2.33 |
| B | 40.23% | 39.72% | 29.46 | 33.61 |
| C | 40.67% | 40.24% | 22.38 | 24.93 |
| D | 46.60% | 45.74% | 21.12 | 23.77 |

## Scalability

The D rehearsal encodes and processes each batch once. A–C results reuse the same component arrays with their own prediction aggregation. Three rows are cold encoder timing, and subsequent rows reuse the initialized encoder. The peak resource figures are process high-water marks. The input used shuffled, legitimate official training texts and unique synthetic string IDs, with labels excluded.

| Rows | D inference (s) | Peak process RSS (GiB) | Peak allocated VRAM (MiB) | Peak reserved VRAM (MiB) |
|---:|---:|---:|---:|---:|
| 3 | 28.61 | 1.34 | 258 | 280 |
| 100 | 1.39 | 1.34 | 313 | 354 |
| 1,000 | 14.75 | 1.38 | 313 | 354 |
| 2,699 | 34.49 | 1.62 | 314 | 354 |
| 4,000 | 45.41 | 1.65 | 314 | 354 |
| 6,000 | 69.57 | 1.65 | 314 | 354 |

The diagnostic notebook also completed all six sizes locally. Its separate 4,000- and 6,000-row warm D times were 104.67 and 148.58 seconds. [Notebook measurements](notebook_scalability_results.csv)

The sparse topic graph queries the entire batch in blocks of 128 rows. Tests covered cross-block duplicates, unequal clusters, isolated rows, sparse neighborhoods and normalized finite probabilities. Reranking uses the original soft probability correction with every class available for each row.

[Full scalability results](scalability_results.csv) · [1, 2, and 4 thread comparison](thread_benchmark.csv) · [Stage telemetry](runtime_profile.csv)

## Deployment state

The prebuilt sklearn slots resolve the historical sklearn serialization mismatch without runtime training. The complete scored Kaggle environment was unavailable locally. The CLI had no configured credentials and no notebook or artifact was uploaded. Run the ordinary diagnostic notebook in Kaggle first. Then use submission variants A, B, C and D in order, advancing only after a successful hidden score for the preceding variant. V1 remains the only verified Kaggle result.

[Attachment guide](../../docs/KAGGLE_V2_2_GUIDE.md) · [Execution manifest](execution_manifest.json)
