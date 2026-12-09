# Variant E evaluation

E applies the existing soft topic-neighbor reranker to B's geometric lexical and frozen LUSR ensemble. E excludes the contrastive head. The evaluation reuses stored component probabilities with explicit class order and the five official prompt-grouped folds. It fits only the topic TF-IDF vectorizer on each training fold and retrieves neighbors globally within its held-out fold. No encoder retraining or embedding regeneration was required.

| Variant | Strength | Balanced accuracy | Macro F1 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| B | 0 | 40.23% | 39.72% | 1.8293 | 0.7605 | 0.1325 |
| C | 0 | 40.67% | 40.24% | 1.6714 | 0.7245 | 0.0307 |
| D | 3.0 | 46.60% | 45.74% | 1.5794 | 0.6734 | 0.0279 |
| E | 1.2 | 45.86% | 45.07% | 1.7825 | 0.7396 | 0.1914 |
| E | 2.0 | 45.79% | 44.87% | 1.7740 | 0.7313 | 0.1782 |
| E | 3.0 | 44.60% | 43.72% | 1.7786 | 0.7246 | 0.1411 |

E at strength 3.0 is the primary comparison because it matches the deployed D reranker. Its balanced accuracy gains over B and C were **4.37 points** (95% interval 2.85–5.97) and **3.93 points** (2.15–5.78). E trailed D by **2.00 points** (95% interval for E−D −3.62 to −0.41). The weaker E strengths were exploratory on the same folds. Both had smaller observed gaps to D, with intervals that included zero. E had higher ECE than B at every tested strength and lower balanced accuracy than D at every tested strength. Reapplying the fold-local graph to C reproduced stored D probabilities to a maximum absolute error of 5.55 × 10⁻¹⁶.

The gains over B and C justify preparing E as an experimental fallback. The notebook reuses the existing pinned lexical, neural and topic datasets. Its batch reranking uses unlabeled competition text and uses no labels, target class counts or additional external data. Kaggle public scores played no role in strength selection. E's private Kaggle CPU run and local run returned the same three example predictions and passed the Parquet checks. D retains submission priority.

- [Variant E notebook](../../kaggle/submission_v2e_reranked_lusr.ipynb)
- [Private Kaggle E notebook](https://www.kaggle.com/code/fad1928/llmprint-v22-e-cpu)
- [Metrics](variant_e_metrics.csv)
- [Per-class metrics](b_vs_c_comparison.csv)
- [Prompt bootstrap intervals](paired_prompt_bootstrap.csv)
