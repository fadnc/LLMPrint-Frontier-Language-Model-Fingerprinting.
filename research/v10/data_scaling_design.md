# V10-D01: audited multi-source data ablation

## Question

Do the already admitted external sources improve attribution when added to the official training fold, and does pooling all sources help more than any single source or a source-balanced sample?

## Scope

This is a controlled, CPU-feasible screening experiment over the 18 official labels. It uses only the V6 Tier A `strict.parquet` export and its source-balanced derivative. The 470,154 quarantined/evaluation/duplicate-citation rows and the screenshot's unresolved GLM shards are excluded. The experiment tests a sparse character/word baseline; it does not claim to estimate the effect on the V7/V9 neural stack.

## Planned conditions

1. Official-only.
2. Official plus the admitted Kaan Claude source.
3. Official plus the admitted LXDLX synthetic source.
4. Official plus the admitted Prvsiyan source.
5. Official plus all 21,386 strict rows.
6. Official plus the 4,533-row source-balanced export.

The completed screening run evaluated conditions 1 and 6 only. The four larger source-specific/full-pool runs are deferred because the first full-source pilot expanded each fold to over 20,000 passages and substantially increased CPU runtime. The two evaluated conditions use the same five shuffled `StratifiedGroupKFold` folds (`seed=42`), grouped by official `prompt_id`. All 18 classes remain in every training fold. Character and word TF-IDF transformations are fitted using only that fold's official training rows plus the condition's admitted external rows. The classifier is fixed before evaluation. External row weights are normalized class-by-class so that each covered class's aggregate external sample weight equals one official-training class mass.

## Metrics and inference

Save explicit row IDs, canonical class order and OOF probabilities. Report full 18-class balanced accuracy, macro F1, class recall, top-three balanced recall, log loss, multiclass Brier score and ECE. Compare each condition with official-only using paired bootstrap resampling of complete prompt groups. This remains repeated evaluation on the official corpus, not an independent test set.

## Limits

The admitted corpus covers only eight classes and is highly imbalanced by class and source. The feature model is deliberately a screening control. Even a positive result justifies a fold-specific neural data ablation; it does not justify adding the quarantined pool or claim a public leaderboard gain. A negative result does not prove external data cannot help a larger adapted reader.

## Completed result

The source-balanced multi-source pool reduced full-corpus grouped BA from 0.3122 to 0.2571 (delta -0.0551; paired prompt-bootstrap 95% interval [-0.0710, -0.0391]). This is a negative result for this sparse classifier and this balancing rule. The per-class changes show the expected coverage asymmetry: some externally covered Claude/Gemini recalls rose, while several uncovered labels fell sharply. The aggregate change must not be interpreted as evidence against all external-data adaptation or as a V9 ensemble result. See `reports/v10/final_report.md` and the saved OOF predictions.
