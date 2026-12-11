# PB115 GLM likelihood feature audit

## Source and provenance

Source: `lumibee/ntl-prefixb-full-115`, dataset ID `13620977`, latest metadata observed 2026-12-11, license declared `CC0-1.0`. Kaggle metadata reports 4,007 downloads at audit time. The data is public and compact (four data/config files); it is suitable for local cross-validation. Kaggle's competition description permits free, publicly available external data and pretrained models.

Files include `flash_features.csv`, `glm53_features.csv`, `paired_token_features.parquet`, and `spec.json`. Each CSV has 2,699 rows, one ID and 24 numeric score summaries. The paired parquet has 2,699 rows and 61 numeric features. Both CSV ID sequences match the official training CSV exactly, row by row. The parquet's feature order matches `spec.json`. SHA-256 values are recorded in `reports/v6/training/pb115_likelihood_oof.json`.

The license is the Kaggle publisher's metadata declaration. The underlying score-generation model revisions, extraction implementation, generation licenses and any upstream selection decisions are not independently documented in this dataset. Therefore this audit establishes public accessibility, declared CC0 status, feature schema and row alignment; it does not certify every upstream model or method claim. The raw per-passage features contain no label column. Any supervised scaling and classifier fitting below used training folds only.

## Fold-local experiment

The 61 raw features were read in declared order. For each archived outer partition, a `StandardScaler` and balanced `LogisticRegression(C=0.1)` were fitted only on its training fold. A conditional two-class GLM-5.3/GLM-5.3-Flash specialist produced OOF probabilities for all rows. This experiment uses no test data and did not access the locked external cohort.

Specialist conditional balanced accuracy was 94.67% on original grouped folds, 94.00% topic-held-out, and 94.33% on each of grouped seeds 103 and 271. This is conditional on evaluating the two GLM classes; it is not 18-class accuracy.

Full 18-class integration redistributed only the existing V5 probability mass between the two GLM classes. The sum of the GLM probabilities was preserved to floating-point precision. Original V5 predictions were genuine V5 OOF predictions with row IDs checked in exact order. Fresh-seed and topic rows use their corresponding precomputed V5 OOF predictions. No GLM specialist training row included its held-out prompt group.

At the exploratory full-strength setting, local BA moved from 42.97% to 46.82% on original folds, 39.56% to 43.60% topic-held-out, 42.30% to 46.04% on seed 103, and 42.63% to 46.34% on seed 271. Prompt-group bootstrap intervals for paired BA gains were respectively +3.15 to +4.48, +3.22 to +4.74, +3.03 to +4.48, and +2.92 to +4.41 percentage points. These environments reuse the official corpus and are repeated internal validation, not independent samples.

On original folds the specialist corrected 128 prior top-1 errors and introduced 24, changing 274 top predictions. GLM-5.3 recall changed 22.67%→63.33%; GLM-5.3 Flash recall changed 22.00%→65.33%. V5 provider accuracy stayed 75.32% because the update preserved provider mass. Calibration worsened at full strength (ECE 13.80%→16.52%), despite log loss improving 1.735→1.673 and Brier 0.735→0.715. Some non-GLM recalls fell; see `pb115_class_recall.csv`.

All blend values are exploratory. The apparent strongest coefficient was read from the same archived internal environments, so it is not a confirmatory selected value. Before deployment, use nested cross-fitting that refits the base V5 stack and the likelihood head without outer-fold examples, then verify the frozen choice on genuinely independent eligible data.

## Practical conclusion

This is the strongest component result so far and justifies investigating raw GLM scoring. It does not yet form a deployable system: the hidden-input feature extractor needs the large GGUF checkpoints, exact source versions and file checksums, offline runtime testing, and a valid private Kaggle diagnostic. No public reference notebook or candidate was uploaded/submitted in this phase.
