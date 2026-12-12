# Public L24 reader OOF artifact audit

## Sources and integrity

The public Kaggle dataset `kaushikkaushik/ntl-honest-oof-l24-readers` is listed as Apache-2.0 and contains three compressed prediction arrays, an extraction script, and a README. Kaggle metadata for the underlying `dhruvtibarewal/nlm-l24-adapters-v5` adapter dataset lists MIT, while the companion README also calls it MIT. The companion notebook describes the adapter predictions as “true OOF.” These statements are publisher-provided; the original adapter training kernel was not retrievable through the authenticated Kaggle CLI in this audit.

The arrays have shape `(5, 2699, 18)` and contain finite log probabilities. Their row IDs exactly match the current official `train.csv` order, and their 18 label names match the competition taxonomy. The archive SHA-256 values are recorded in `reports/v8/execution_manifest.json`.

## Fold provenance finding

The supplied extraction script does not carry an independently recorded fold ID per row. It derives one by using the true label of each passage to find, for each `prompt_id`, the adapter with the lowest mean log probability on that prompt's true classes. It then calls those selected predictions OOF. That selection uses evaluation labels. This is a label-informed fold reconstruction and is not an acceptable basis for an unbiased OOF metric unless the fold mapping is independently verified from the adapter trainer's source or manifest.

As a forensic cross-check, the label-informed assignment matches exactly for all three readers with a round-robin split obtained by sorting prompt IDs, shuffling with NumPy `RandomState(0)`, then assigning prompt index modulo five. The fold sizes are 540, 539, 540, 540, and 540. A separate public LoRA24 training notebook documents that same split construction for its own run, but does not establish that the published `q14v5`, `q8v5`, and `ll8v5` weights were made by that exact trainer. The original adapter trainer source and an artifact-to-split manifest remain unavailable. Exact agreement is strong lineage evidence, but it does not undo the outcome-informed discovery process or independently establish checkpoint training exclusions.

## Exploratory replay (not valid OOF evidence)

Using the candidate round-robin seed-0 mapping produces these figures:

| Reader / blend | BA | Macro F1 | Log loss |
|---|---:|---:|---:|
| q14v5 | 0.6346 | 0.6338 | 1.1051 |
| q8v5 | 0.6146 | 0.6119 | 1.1029 |
| ll8v5 | 0.5968 | 0.5967 | 1.1833 |
| Geometric blend, weights 3:2:1 | 0.6428 | 0.6410 | 1.0029 |

These numbers are diagnostic only. They are not promoted as valid OOF results, do not establish a V7 complementarity gain, and must not be used to select an ensemble. No confidence interval is reported because uncertainty in the reconstructed fold mapping is not represented by an ordinary prompt bootstrap.

## Decision and next evidence needed

The arrays are useful for forensic inspection and reproducing the public recipe, but the current V8 gate rejects them as confirmatory validation. To qualify them, obtain the original adapter training script or a contemporaneous fold manifest that links each `*_f0`…`*_f4` adapter to a predeclared prompt split, then rerun the OOF extraction using that mapping without consulting validation labels. The adapter data card says “Name That LLM challenge train.csv plus external data created till now,” so exact external-source usage and rights also need review before competition deployment.

The public archives and source are available at [the OOF dataset](https://www.kaggle.com/datasets/kaushikkaushik/ntl-honest-oof-l24-readers), [the companion grouped-CV notebook](https://www.kaggle.com/code/kaushikkaushik/ntl-honest-oof-and-prompt-grouped-cv), and [the adapter dataset](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5). Re-download with `kaggle datasets download kaushikkaushik/ntl-honest-oof-l24-readers --path research/v8/references/l24_oof --unzip`.

No V8 competition candidate is promoted from this audit. V7 remains champion at public BA 0.586.
