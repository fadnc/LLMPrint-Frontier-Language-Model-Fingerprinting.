# V5 baseline reproduction

The pinned 64-GELU Claude specialist and fixed conditional recipe reproduced V5 on all archived environments. The probability files use the official 18-label order. Every evaluation fold has all classes and zero cross-partition prompt overlap.

| Environment | Balanced accuracy | Macro F1 |
| --- | ---: | ---: |
| Original grouped | 42.97% | 42.24% |
| Topic-held-out | 39.56% | 38.84% |
| Grouped 103 | 42.30% | 41.48% |
| Grouped 271 | 42.63% | 41.78% |

The V5 release manifest and its payload, pinned releases for B and V4, and all nine canonical V6 Parquets passed hash verification. V6 contains normalized duplicates of 4,435 of the original 5,000 V5 training passages. The lockbox matched neither normalized text nor prompt strings against the prior locked evaluation cohorts. Shared unrecorded or paraphrased ancestry remains possible. Lockbox labels were unopened.

Prior V5 production validation recorded three CPU/GPU label matches and a maximum absolute batch-invariance probability change of 2.09e-7. Those hardware observations come from the pinned V5 deployment evidence. V6 reproduced out-of-fold results using cached features. Kaggle returned complete submission 59683300 at 0.409 during this checkpoint. [V5 notebook](https://www.kaggle.com/code/fad1928/llmprint-v5-independent-cpu)
