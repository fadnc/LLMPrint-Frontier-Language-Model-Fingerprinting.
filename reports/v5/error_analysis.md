# V5 error analysis

Gemini 3.8 Flash was mistaken for 3.7 Flash 52 times. The reverse occurred 43 times. Both confusions occurred in every outer fold. Together the 95 errors represent a theoretical maximum recoverable 3.52 balanced-accuracy points in the historical corpus. GPT-5.6 Terra was predicted as Luna 34 times, and Sol as Luna 31 times. GLM 5.3 and GLM 5.3 Flash had 61 reciprocal errors. Claude Fable 5 had 14.09% recall and 68 cross-provider mistakes, including 28 to GLM 5.3 and 23 to GLM 5.3 Flash. Within-provider correction cannot address those Fable errors unless the provider is already correct.

V4's exact top-one accuracy is 42.05%. Top-two, top-three and top-five class-balanced recall are 62.53%, 74.95% and 89.59%. These are ceilings for a perfect reranker restricted to the respective candidate sets. Supplying the true provider while keeping V4's conditional model ranking yields 57.61% balanced accuracy. Perfect specialists restricted to the provider of the current top-one prediction yield a 73.83% ceiling. V4's reported 75.32% provider accuracy instead uses the highest aggregated provider mass, so the two statistics refer to different routing rules.

The directed weighted confusion graph is available as an edge list. The class-level file reports precision, recall, F1, top-k recall, true probability, margin and the cross-provider error breakdown. V4 reached 35.38% balanced accuracy below 75 words and 48.67% at 175 words or more in the historical folds.

[Edges](confusion_pairs.csv) [Matrix](confusion_matrix.csv) [Class metrics](per_class_metrics.csv) [Oracles](oracle_analysis.csv) [Strata](robustness_results.csv)
