# LLMPrint V2 final report

## Result

The released `rerank_extended_geometric_strength3` achieved **46.60%** pooled balanced accuracy and **45.74%** macro F1. V1 reproduced at 34.56% with exact OOF agreement. The gain was **+12.04 percentage points** (+34.8% relative), with a paired prompt-bootstrap 95% interval of +10.04 to +14.08 points. The historical V1 public Kaggle score of 34.80% was supplied by the user. V2 uses the same development folds and has no external confirmation or public Kaggle score.

## Data and transfer

The audit found 2,699 official passages, 7,014 verified external training candidates, and 30,280 quarantined examples. Alternate CSV, Parquet, and workbook representations were counted once per collection. The selected submission recipe uses official labels only. [External audit](external_data_audit.md) · [Leakage report](leakage_report.md)

- dense reached 30.23%.
- external_official reached 29.82%.
- external_linear_weighted reached 29.52%.
- external_linear_balanced_25 reached 29.26%.
- external_linear_balanced_100 reached 29.01%.
- external_linear_balanced_50 reached 28.64%.
- external_linear_all reached 28.04%.
- external_linear_quality reached 27.56%.

## Neural experiments

Frozen LUSR logistic reached 34.19% and its MLP head reached 35.53%. The cross-prompt contrastive plus provider multitask head reached 35.90%. The transformer pilot reduced the debug minibatch loss from 3.108 to 0.047. The selected epoch scored 26.48% on its single outer fold with 1,727 training examples and peak GPU allocation of 859 MiB. The outer pilot result is excluded from the five-fold leaderboard. [Neural pilot](transformer_pilot_outer0.json) · [Checkpoint candidates](../../research/v2/model_candidates.md)

## Architecture

```mermaid
flowchart LR
    T[Passage text] --> A[Character and word TF-IDF plus stylometry]
    T --> M[Multiview lexical style classifier]
    T --> B[Frozen LUSR vectors]
    B --> C[Regularized style classifier]
    B --> D[Prompt-blocked contrastive head]
    A --> E[Geometric probability aggregation]
    M --> E
    C --> E
    D --> E
    T --> G[Text-only topic neighborhood]
    G --> R[Soft candidate correction]
    E --> R
    R --> S[Ordered class predictions]
```

The selected recipe uses fused, lusr, contrastive, lexical. Topic inference saw the entire unlabeled held-out batch and identified text-similar neighbors. Weight in valid same-prompt neighbors averaged 99.01%. Every label remains available after correction. The robustness stress test sampled smaller batches with missing peers. [Ensemble analysis](ensemble_analysis.md) · [Error analysis](error_analysis.md)

## Model leaderboard

All table entries use the original five official folds. Fit times include component training where those durations are recorded. Results from aggregation, context penalties and model selection on these folds are exploratory.

| Rank | Model | Balanced accuracy | Macro F1 | Fold SD (pp) | Fit seconds | Status |
|---:|---|---:|---:|---:|---:|---|
| 1 | rerank_extended_geometric_strength3 | 46.60% | 45.74% | 1.81 | 1350.3 | exploratory_ensemble |
| 2 | rerank_extended_geometric_strength2 | 46.38% | 45.58% | 2.23 | 1350.3 | exploratory_ensemble |
| 3 | rerank_extended_geometric | 45.01% | 44.28% | 2.70 | 1350.3 | exploratory_ensemble |
| 4 | rerank_combined_geometric_strength3 | 44.16% | 43.51% | 2.41 | 491.0 | exploratory_ensemble |
| 5 | rerank_multiview_geometric_strength3 | 44.16% | 43.47% | 2.52 | 1201.7 | exploratory_ensemble |
| 6 | rerank_combined_geometric_strength2 | 44.04% | 43.39% | 2.27 | 491.0 | exploratory_ensemble |
| 7 | rerank_multiview_geometric_strength2 | 43.60% | 42.89% | 2.56 | 1201.7 | exploratory_ensemble |
| 8 | rerank_combined_rank | 43.23% | 42.26% | 1.70 | 491.0 | exploratory_ensemble |
| 9 | rerank_combined_geometric | 42.97% | 42.31% | 2.28 | 491.0 | exploratory_ensemble |
| 10 | rerank_multiview_geometric | 42.67% | 42.01% | 2.44 | 1201.7 | exploratory_ensemble |
| 11 | rerank_lexical | 41.97% | 41.12% | 1.27 | 870.3 | exploratory_ensemble |
| 12 | rerank_lexical_strength2 | 41.67% | 40.86% | 1.90 | 870.3 | exploratory_ensemble |
| 13 | rerank_combined_rank_strength2 | 41.41% | 40.20% | 1.46 | 491.0 | exploratory_ensemble |
| 14 | rerank_lexical_strength3 | 40.56% | 39.75% | 1.99 | 870.3 | exploratory_ensemble |
| 15 | encoder_lexical_geometric | 39.90% | 39.60% | 1.84 | 1167.5 | exploratory_ensemble |
| 16 | lexical_style_encoder_geometric | 39.82% | 39.45% | 1.11 | 480.0 | exploratory_ensemble |
| 17 | provider_specialists | 39.75% | 39.29% | 1.67 | 23.1 | complete |
| 18 | encoder_lexical_arithmetic | 39.75% | 39.39% | 1.49 | 1167.5 | exploratory_ensemble |
| 19 | lexical_style_encoder_rank | 39.64% | 39.28% | 1.34 | 480.0 | exploratory_ensemble |
| 20 | encoder_lexical_rank | 39.60% | 39.26% | 1.11 | 1167.5 | exploratory_ensemble |
| 21 | rerank_fused_strength2 | 39.60% | 38.63% | 2.95 | 159.6 | exploratory_ensemble |
| 22 | rerank_fused | 39.19% | 38.39% | 2.45 | 159.6 | exploratory_ensemble |
| 23 | rerank_fused_strength3 | 39.01% | 38.07% | 2.91 | 159.6 | exploratory_ensemble |
| 24 | rerank_combined_rank_strength3 | 38.86% | 37.58% | 1.37 | 491.0 | exploratory_ensemble |
| 25 | rerank_contrastive_strength3 | 38.75% | 38.29% | 2.59 | 34.2 | exploratory_ensemble |
| 26 | rerank_contrastive_strength2 | 38.49% | 38.02% | 3.28 | 34.2 | exploratory_ensemble |
| 27 | lexical_style_encoder_arithmetic | 38.16% | 37.75% | 1.13 | 480.0 | exploratory_ensemble |
| 28 | lexical | 38.08% | 37.48% | 1.75 | 859.3 | complete |
| 29 | rerank_contrastive | 37.78% | 37.36% | 2.94 | 34.2 | exploratory_ensemble |
| 30 | encoder_only_geometric | 37.16% | 36.74% | 1.89 | 331.4 | exploratory_ensemble |
| 31 | encoder_only_rank | 36.82% | 36.41% | 1.89 | 331.4 | exploratory_ensemble |
| 32 | encoder_only_arithmetic | 36.60% | 36.16% | 1.57 | 331.4 | exploratory_ensemble |
| 33 | contrastive | 35.90% | 35.45% | 1.44 | 23.1 | complete |
| 34 | frozen_mlp | 35.53% | 35.32% | 2.36 | 23.2 | complete |
| 35 | rerank_lusr | 35.45% | 35.22% | 2.57 | 319.3 | exploratory_ensemble |
| 36 | fused | 34.56% | 33.95% | 1.53 | 148.6 | complete |
| 37 | rerank_lusr_strength2 | 34.49% | 34.21% | 2.30 | 319.3 | exploratory_ensemble |
| 38 | lusr | 34.19% | 34.26% | 1.51 | 308.2 | complete |
| 39 | rerank_lusr_strength3 | 32.64% | 32.39% | 1.64 | 319.3 | exploratory_ensemble |
| 40 | dense | 30.23% | 28.94% | 1.43 | 726.2 | complete |
| 41 | external_official | 29.82% | 29.95% | 1.17 | 10.6 | complete |
| 42 | external_linear_weighted | 29.52% | 29.84% | 0.54 | 67.4 | complete |
| 43 | external_linear_balanced_25 | 29.26% | 29.48% | 1.47 | 7.1 | complete |
| 44 | external_linear_balanced_100 | 29.01% | 29.20% | 0.67 | 78.3 | complete |
| 45 | external_linear_balanced_50 | 28.64% | 28.81% | 0.59 | 26.0 | complete |
| 46 | external_linear_all | 28.04% | 27.84% | 1.31 | 60.7 | complete |
| 47 | external_linear_quality | 27.56% | 27.40% | 1.09 | 43.8 | complete |

## Deployment

The training recipe uses a version check before loading Joblib and can refit offline to avoid mismatched scikit-learn deserialization. The CLI produced 3 validated interactive predictions. On the local benchmark, 4,000 passages took 156.20 seconds and the offline ZIP was 483.5 MiB. The Kaggle notebook and artifact still need to run in Kaggle’s scoring environment. [Deployment guide](../../docs/KAGGLE_V2_SUBMISSION_GUIDE.md) · [Resource record](resource_usage.json)

## Unresolved experiments

No assumption of a fixed hidden class balance was used. Recovery of topic neighbors is measured only on official validation prompts, and hidden batches may differ. The public source pool labels cover eight classes after strict version checks. Source-conditioned effects, external representation pretraining, topic-held-out confirmation, full transformer CV, byte CNNs, POS features, and reference-model likelihood remain outside the completed measurements. [Manifest](execution_manifest.json)
