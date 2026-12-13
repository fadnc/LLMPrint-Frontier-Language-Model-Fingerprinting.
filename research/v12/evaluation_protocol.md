# V12 evaluation protocol

## Data and folds

The official competition training file is pinned by SHA-256
`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707` (2,699 rows,
150 prompt groups, 18 classes). The frozen-feature probes use the repository's five
fold `StratifiedGroupKFold` assignments with seed 42, grouped by `prompt_id`. Their
row IDs and fold IDs were checked against the archived V5 OOF artifact. The held-out
external cohort was not accessed.

All PCA, scaling and classifier fitting occur within each fold. A layer is treated as
a prespecified probe in its own result row. The best layer among the eight is an
exploratory, post-selection result; its ordinary bootstrap interval is not a nested
selection estimate. Pairwise comparisons use the same rows and prompt-group bootstrap.

## Evidence boundaries

These experiments repeatedly reuse the official development corpus. They are not
independent external validation. V9-C has no verified row-aligned OOF matrix, so the
V12 study cannot make an unbiased V9-C fusion estimate. V5's archived OOF is an
aligned historical comparator, not an untouched confirmatory set. The final 300-row
Claude lockbox remains unopened in V12.

The likelihood classifier uses only token statistics computed from the unchanged
Qwen3-8B-Base model. It is reference-model likelihood, not likelihood under any of
the 18 target generators.
