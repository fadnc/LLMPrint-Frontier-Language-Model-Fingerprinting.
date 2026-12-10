# LLMPrint Kaggle deployment history

Through December 10, 2026. **V4 is the current champion at 0.401**, up 0.053 from V1. The 0.600 target remains 0.199 away. Local balanced accuracy and macro F1 use the five official prompt-grouped folds. Public scores come from Kaggle's hidden reruns.

| Release | Change from the comparison baseline | Local balanced accuracy | Local macro F1 | Kaggle public score | Submission ID |
|---|---|---:|---:|---:|---|
| V1 | Character and word TF-IDF plus stylometry, fused with logistic regression | 34.56% | 33.95% | 0.348 | `59567909` |
| V2 | Added multiview lexical, frozen LUSR and contrastive heads, then soft topic-neighbor reranking | 46.60% | 45.74% | Hidden rerun failed | `59573567` |
| V2.1 | Attempted a deployment repair for V2. The exact uploaded code and artifact could not be verified | — | — | Hidden rerun failed | `59574553` |
| V2.2 A | Added the V2 multiview lexical classifier to the V1 fusion | 37.38% | 36.73% | 0.359 | `59600748` |
| V2.2 B | Added the frozen LUSR embedding classifier to A | 40.23% | 39.72% | 0.398 | `59604234` |
| V2.2 C | Added the contrastive LUSR head to B | 40.67% | 40.24% | 0.387 | `59605185` |
| V2.2 D | Added strength-3.0 soft topic-neighbor reranking to C, restoring the full V2 recipe | **46.60%** | **45.74%** | 0.374 | `59624598` |
| V2.2 E | Applied the same reranker to B to test its effect without the contrastive head | 44.60% | 43.72% | 0.357 | `59626558` |
| V3 | Blended B with a new classifier trained on raw and topic-centered LUSR embeddings. The graph contributes to features and the final probabilities skip reranking | 44.82% | 44.84% | 0.371 | `59627476` |
| V3.1a | Added a five-way Claude specialist to V3. It redistributes Claude model probabilities within the original Claude provider mass | 45.34% | 45.39% | 0.373 | `59628151` |
| V4 | Independently scores each passage using B, frozen LUAR and the within-Claude specialist | 42.04% | 41.39% | **0.401** | `59639863` |

## V1, V2 and V2.1

- **V1** established the offline CPU submission and Parquet contract. It was the first verified hidden-test score.
- **V2** shipped the full ensemble as an offline artifact bundle. Its compatibility path could refit the recipe on Kaggle when serialization dependencies differed. The three-row notebook save succeeded, but the hidden rerun threw an exception.
- **V2.1** also saved successfully on three rows, but inference rose from 107.85 seconds in V2 to 842.46 seconds. The LUSR loop reported 1.86 seconds, leaving 840.60 seconds outside that timer. Local profiling confirmed that the old timer omitted imports and encoder initialization. The full delay and original hidden traceback remain unverified. [Runtime investigation](../reports/v2_2/root_cause_analysis.md) · [Artifact verification](../reports/v2_2/artifact_verification.md)

## V2.2 deployment repair and incremental rollout

- Replaced runtime refitting with prebuilt scikit-learn 1.6.1 and 1.7.1 artifact slots. Split shared artifacts into lexical, neural and topic releases. Each notebook pins its mounts and SHA-256 manifests and reports imported source paths.
- Added stage telemetry, bounded feature and neighbor computation, dynamic test input loading, and Parquet readback with exact ID coverage and class checks. The repaired V2 implementation matched all 100 archived regression predictions.
- Fixed Kaggle staging by running dataset uploads from their staging directories and adding a Python 3 kernelspec after the first diagnostic failed in Papermill. The repaired diagnostic validated all four initial variants at six batch sizes through 6,000 rows. D passed both 4,000- and 6,000-row Kaggle CPU rehearsals.
- Automated private uploads, pinned notebook-version submissions, quota checks, score monitoring and resumable state. A validated the CPU path. B was moved to a separate CPU notebook after the T4 queue stalled. The subsequent scored variants also used CPU.
- B improved on A by **0.039**. Adding the contrastive head in C reduced the public score by **0.011**. Adding reranking reduced the public score by **0.013** for D versus C and **0.041** for E versus B, despite gains on the grouped folds. [Deployment record](../reports/kaggle/deployment_report.md) · [Rollout comparison](../reports/kaggle/v2_2_rollout_review.md)

## V3 and V3.1a

- **V3** reused B's pinned artifacts and a single frozen LUSR pass. The new head subtracts a weighted topic-neighbor centroid from each embedding, combines that residual with the raw embedding and blends the head into B at a fixed 0.25 geometric weight. The new head was packaged in a separate private artifact dataset. Grouped balanced accuracy increased **4.60 percentage points** over B, with a paired 95% interval of **+2.89 to +6.19 points**, but the public score fell by **0.027**. [V3 evaluation](../reports/v3/evaluation.md) · [V3 notebook](../kaggle/submission_v3_topic_residual.ipynb)
- **V3.1a** verified the public CC0 Claude dataset against the supplied local files, excluded **3,857 official-prompt replays** and retained **19,910 screened passages**. The specialist trained on **5,000 passages from 1,000 complete prompt groups**, with unchanged official validation folds. The release added only the fitted specialist to the pinned V3 inference stack. Public score improved **0.002** over V3 and remained **0.025** below B. [Claude source audit](../reports/v3_1a/claude_source_audit.md) · [V3.1a evaluation](../reports/v3_1a/evaluation.md) · [V3.1a notebook](../kaggle/submission_v31a_claude_specialist.ipynb)

## Current deployment state

The V4 CPU notebook version 1 completed hidden scoring at 0.401 and superseded B by 0.003. B CPU version 1 remains the frozen comparison and rollback release. The earlier V2 and V2.1 exceptions remain unresolved. The last quota check after V4 showed zero slots remaining. [V4 final report](../reports/v4/final_report.md)

- [Pinned notebook versions, artifact checksums and submission state](../reports/kaggle/deployment_state.json)
- [Kaggle automation and resume commands](KAGGLE_AUTOMATION.md)

## V5 staged candidate

The independent pooled Claude specialist passed the local promotion gates. Kaggle verified the private version-1 artifact shard, completed the 100-passage CPU diagnostic, and completed the version-1 production example run. The daily competition allowance was zero after verification. V5 has no hidden-test result, and V4 remains the production champion at 0.401. [Research and deployment evidence](../reports/v5/final_report.md)
