# V2.2 rollout review and V3 handoff

| Variant | Submission ID | Kaggle public score | Grouped OOF BA |
|---|---|---:|---:|
| V1 | 59567909 | 0.348 |  |
| A | 59600748 | 0.359 |  |
| B | 59604234 | 0.398 | 40.23% |
| C | 59605185 | 0.387 | 40.67% |
| D | 59624598 | 0.374 | 46.60% |
| E | 59626558 | 0.357 | 44.60% |

Best verified public score is **0.398** (variant B). The 0.600 target gap is 0.202.

B versus C tests the addition of the contrastive head. D versus C tests reranking with the contrastive head present, and E versus B tests it without that head. D versus E compares the two reranked ensembles at the same strength. Treat public scores as deployment observations and use the paired prompt-fold intervals for local uncertainty.

| Contrast | Public difference | Grouped OOF BA difference |
|---|---:|---:|
| C minus B | -0.011 | +0.45% |
| D minus C | -0.013 | +5.93% |
| E minus B | -0.041 | +4.37% |
| D minus E | +0.017 | +2.00% |
