# V10 research journal

## 2026-12-13 — V9 score review and first data-pooling test

- Authenticated Kaggle history confirmed V9-C submission `59795450` at 0.605 public balanced accuracy; V9-A (`59774444`) scored 0.587 and V7 (`59707527`) scored 0.586. V9-C is the current measured leader; V7 remains a rollback release.
- Committed the V9 result record as `edd6f27` before creating the V10 branch.
- Hypothesis: an audited, source-balanced pool may improve a sparse char/word attribution control under prompt-grouped validation.
- Inputs were checksum-verified against the official 2,699-row train file and the V6 strict/source-balanced exports. Only Tier A admitted passages were used. No lockbox or hidden test labels were inspected.
- Five shuffled stratified group folds (seed 42, grouped by official `prompt_id`) were used. TF-IDF and the classifier were fitted anew in each fold. OOF IDs, class order, fold IDs and probabilities were saved.
- Result: official-only BA 0.3122; official plus 4,533 source-balanced external passages BA 0.2571. Paired prompt bootstrap delta -0.0552, 95% interval [-0.0710, -0.0391]. Source-balanced per-class results raised several covered Claude/Gemini recalls but sharply reduced several uncovered class recalls.
- Interpretation: this pooling and sample-weighting recipe hurts this sparse full-taxonomy baseline. The class-coverage imbalance is a plausible mechanism, not a proven causal explanation. This experiment says nothing direct about the V9 Qwen stack or public score.
- Run limitation: the initial six-condition plan was too expensive on local CPU; individual source and full 21,386-row conditions remain deferred. The bounded comparison was official-only vs source-balanced only.
- Implementation issue: corrected a duplicate DataFrame column insertion after the first run; reran the selected conditions to completion. Ruff passed on the experiment script. A scikit-learn warning notes that `liblinear` multiclass support is deprecated; it did not affect this run but must be addressed before relying on future reruns.

## Next decision

Do not add this external pool to V9. A justified next experiment would be a fold-local external-adaptation ablation limited to the five Claude labels and three admitted Gemini labels, followed by a separately measured fusion with a valid baseline. The existing V7/V9 checkpoints do not supply verified aligned OOF probabilities, so no neural-stack gain should be claimed without an eligible evaluation design.
