# Official-only ModernBERT training report

- Kernel: `fad1928/llmprint-v8-modernbert-oof-train`, version 1
- Base: `answer-ai/modernbert/Transformers/large/2`, Apache-2.0
- Training data: official `train.csv` only; no external response data
- Rows/classes/groups: 2,699 / 18 / 150
- Validation: five `StratifiedGroupKFold` folds, grouped on `prompt_id`, seed 42; zero group overlap.
- Configuration: fixed 2 epochs, batch 4, accumulation 4 (effective 16), max length 512, LR 1e-5, weight decay .01, FP16 autocast. No checkpoint selection on OOF labels.
- Runtime: 1,372.66 seconds; T4 x2 attached, `cuda:0` used. Peak allocated 9.23 GB, reserved 9.87 GB, RSS 1.78 GB.

## Metrics

| Metric | OOF |
|---|---:|
| Balanced accuracy | 0.2241 |
| Macro F1 | 0.2189 |
| Class-balanced top-2 recall | 0.3905 |
| Class-balanced top-3 recall | 0.5313 |
| Provider accuracy | 0.5969 |
| Log loss | 2.2373 |
| Brier score | 0.8598 |
| ECE (10 bins) | 0.0199 |
| Prompt-group bootstrap 95% interval | 0.2078?0.2407 |

Fold BA values: 0.2852, 0.2685, 0.2093, 0.1391, 0.2185. This is one grouped seed on the official corpus, which has been reused in prior development. It is not independent validation. The result is not comparable to the V7 public leaderboard score.

## Decision

Reject this model as a standalone competition candidate. Provider accuracy is materially better than exact-model balanced accuracy, indicating unresolved within-provider discrimination. V7 has no valid OOF probabilities, so a blend cannot be evaluated without leakage. V7 remains champion.

## Artifacts

- OOF predictions: `research/v8/training_output/v8_modernbert_oof/oof_predictions.npz`
- Row/fold alignment: `research/v8/training_output/v8_modernbert_oof/oof_alignment.csv`
- Metrics: `research/v8/training_output/v8_modernbert_oof/metrics.json`
- Full run manifest: `research/v8/training_output/v8_modernbert_oof/run_manifest.json`
- Per-class, per-provider, per-fold and confusion outputs: `reports/v8/modernbert_oof_*.csv`
