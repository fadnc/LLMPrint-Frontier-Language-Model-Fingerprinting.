# Validation strategy

Use shuffled five-fold `StratifiedGroupKFold` with seed 42, `model` for stratification and `prompt_id` for grouping. Verify disjoint prompts, one validation prediction per row, and class support per fold. Fit learned preprocessing within each training fold and tune without using the evaluation fold for selection. Save fold assignments with data fingerprints. Report fold mean and standard deviation of balanced accuracy, pooled out-of-fold metrics, macro F1, per-class recall, and confusion matrices. Document missing class support before comparing scores.
