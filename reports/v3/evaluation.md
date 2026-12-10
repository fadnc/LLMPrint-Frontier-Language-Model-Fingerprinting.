# V3 topic-residual encoder

B remains the verified Kaggle champion at 0.398. D and E both completed their hidden reruns, scoring 0.374 and 0.357. The paired V2.2 ablations put both reranked variants above their independent anchors locally and below them on the public leaderboard. This reversal is evidence of poor transfer for the reranking configuration. Its hidden-test cause is unknown.

The V3 experiment fit the topic vocabulary, scaler and linear classifier exclusively on each training partition. The frozen LUSR vectors were reused unchanged. Training and validation neighborhoods were constructed separately from text, with no prompt IDs or author labels in the representation. Every fold held out 30 prompts covering all 18 classes. The D control reproduced the saved V2.2 probabilities.

| Candidate | Grouped balanced accuracy | Macro F1 |
|---|---:|---:|
| Raw LUSR head | 35.31% | 35.34% |
| Residual head | 40.60% | 40.79% |
| Raw plus residual head | 41.27% | 41.29% |
| B control | 40.23% | 39.72% |
| **B plus raw/residual head** | **44.82%** | **44.84%** |
| D control | 46.60% | 45.74% |
| D plus raw/residual head | 47.38% | 46.88% |
| D plus learned neighbor compatibility | 46.79% | 45.92% |

B plus the new head improved by **4.60 percentage points** over B, with a paired prompt bootstrap 95% interval of **+2.89 to +6.19 points**. Both additions to D had intervals crossing zero. The promoted V3 candidate is B plus the new head at a fixed 0.25 geometric weight. Its probabilities receive no post-prediction reranking. The topic graph contributes to encoder features only.

The reranking stress test replaced validation graph edges with random unlabeled passages. The original graph assigned about 99.0% of edge weight to same-prompt peers. Replacing half the edges reduced this to about 51.0% and made reranking worse than independent prediction by 2.01 points on B and 0.84 points on C. This establishes sensitivity to graph quality in controlled validation. It does not measure the hidden graph.

- [Kaggle rollout review](../kaggle/v2_2_rollout_review.md)
- [V3 fold metrics](topic_residual_metrics.csv)
- [V3 paired intervals](topic_residual_intervals.json)
- [Reranking stress results](rerank_stress.csv)

Noise-augmented training at 25% random graph replacements did not improve transfer on the controlled stress folds. It reduced clean accuracy from 44.82% to 43.34% and its gains at 50% replacement were inconclusive. This candidate was not promoted. [Graph robustness results](graph_robustness.csv)

The CPU notebook completed the hidden test as submission 59627476 and scored **0.371**. That is 0.027 below B despite a +4.60-point grouped gain. Removing the probability reranker left a dependency on the topic graph in the encoder features, so this result does not isolate graph quality as the cause. The fixed V3.1a ablation estimates the effect of the screened Claude specialist on the same V3 base.
