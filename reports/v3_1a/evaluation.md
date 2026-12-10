# V3.1a grouped evaluation

The specialist was trained with 5,000 screened Claude passages from 1,000 complete five-model prompt ancestries. Each outer fold used official Claude rows only from its training partition. The external examples had the same total training weight as the official Claude examples, and official validation rows were untouched. The model changes the exact-label distribution within Claude while preserving the baseline provider mass and every non-Claude probability.

| Anchor | Specialist | Grouped BA | Macro F1 | Claude conditional accuracy |
|---|---|---:|---:|---:|
| B | None | 40.23% | 39.72% | 52.07% |
| B | Official only | 40.04% | 39.54% | 52.20% |
| B | Screened external | 40.71% | 40.22% | 54.07% |
| V3 | None | 44.82% | 44.84% | 62.48% |
| V3 | Official only | 44.93% | 45.02% | 62.35% |
| V3 | Screened external | **45.34%** | **45.39%** | **63.55%** |
| D | None | 46.60% | 45.74% | 63.02% |
| D | Official only | 46.53% | 45.80% | 63.55% |
| D | Screened external | 46.56% | 45.76% | 64.75% |

On the V3 anchor, the external head gained **0.41 points** against an official-only specialist (paired 95% interval **+0.15 to +0.70**) and **0.52 points** against V3 alone (interval **−0.04 to +1.07**). The matched control supports a modest benefit from the external data. The interval against unmodified V3 includes zero. Treat V3.1a as a measured ablation, with no claim of promotion from local gains alone.

- [Claude source audit](claude_source_audit.md)
- [Metrics](specialist_metrics.csv)
- [Paired intervals](specialist_intervals.json)
- [CPU notebook source](../../kaggle/submission_v31a_claude_specialist.ipynb)

## Kaggle outcome

The offline CPU notebook completed the hidden rerun. Submission 59628151 scored **0.373**, up **0.002** from V3 (0.371) and **0.025** below B (0.398). This confirms the observed small public-score change for the tested specialist. The public score provides no per-class feedback, so it cannot confirm a Claude-specific hidden-set gain. B remains the production champion. One submission slot remained after this run. [Kaggle notebook](https://www.kaggle.com/code/fad1928/llmprint-v31a-claude-specialist-cpu)
