# V11 evaluation protocol

## Objective

V11 extends prior frozen LUSR specialist work with a controlled Gemini ablation. It does not retrain the V9 production readers. V9-C has no verified row-aligned OOF probabilities; consequently V11 candidate integrations use the verified V5 OOF matrix as a diagnostic baseline and are not measurements of V9-C.

## Rows, groups, and folds

The official 2,699-row training data were loaded through the existing V6 loader. The archived `champion_v4_oof.csv`, `V4_grouped_103.csv`, `V4_grouped_271.csv`, and `V4_topic_571.csv` fold assignments were reused through `scripts/v6/v6_baseline.py`. The existing partition loader checks that each fold has all 18 labels and no shared `prompt_id` across train and validation. V5 probabilities were aligned by exact `id` order and canonical 18-class order. Original, seeds 103 and 271, and topic-held-out environments reuse the same official corpus; they are repeated internal evaluations, not independent samples.

## Specialist fitting

Feature vectors were read from checksum-bound, frozen LUSR mean-pooled layer caches. The experiment compared layer 6 with concatenated layers 6 and 12. Each outer fold fit `StandardScaler` and multinomial logistic regression (`C=0.12`, `max_iter=1000`) using only permitted outer-training official rows plus the specified external arm. Official-only fits used the training fold only. External-only fits did not use official training rows. Pooled fits assigned equal total weight to each observed class-by-source cell. The external corpus contained Gemini 3.1 Pro Preview, 3.6 Flash, and 3.8 Flash, but no admitted 3.7 Flash rows.

The 4-way official classifier included all four official Gemini labels. Three-way specialists covered only 3.1, 3.6, and 3.8. The 3.6/3.8 pair was a specific sibling control. No external rows were assigned to 3.7.

## Full-taxonomy comparison

Each specialist was integrated with V5 OOF probabilities using one predeclared 0.30 arithmetic correction. For supported columns, the base probability mass is preserved and only the conditional distribution inside the subset changes. The three-class specialist leaves Gemini 3.7 probability exactly unchanged. Paired prompt bootstrap intervals were computed for full 18-class balanced-accuracy change. Probability normalization, subset-mass invariance, and outside-class equality are asserted by the integration helper.

No candidate was selected on the prior external lockbox. V9-C was not tuned or scored with this V5-based evaluation. No leaderboard score was used to choose weights.

## Limits

The same official examples have been reused for years of model development, and the validation comparisons are exploratory. The external Gemini sample is only 381 passages from one admitted source and supports only three classes. The 3-way external-only evaluation is a source transfer diagnostic, not a source-independent test. Rights status follows the existing source-level audit; provenance tier alone is not a grant of provider rights. No new Qwen hidden-state extraction, Qwen LoRA training, likelihood scoring, or Kaggle submission was performed in this checkpoint.
