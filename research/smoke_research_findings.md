# Findings from the smoke sprint

1. **Complementary features.** Character and word TF-IDF together reached 34.08% balanced accuracy on unseen prompts. Adding stylometry reached 34.56%. Independently treating this increment as established would require confirmation.
2. **Formatting matters.** Explicit punctuation features mattered more in the stylometric ablation than raw length features. Removing punctuation from held-out passages dropped fused accuracy by 19.78 percentage points. This is a distribution-shift result. It cannot establish that the classifier relies on a single linguistic mechanism.
3. **Topic suppression retains signal.** The normalized structural character representation reached 29.23% and the function-word representation reached 20.19%. These experiments reduce content information while leaving some correlated topic and format cues.
4. **Provider and exact-model attribution differ.** Provider accuracy was 67.88%, and 50.91% of exact-model errors were within-provider. The soft stylometric hierarchy scored below the direct stylometric classifier.
5. **Passage length is a confounder.** A length-only model exceeded chance and descriptive accuracy increased with passage length. The model improved over length alone, and the 75-word stress test showed a further cost for shorter input.
6. **Rank aggregation merits confirmation.** The exploratory rank ensemble improved on the selected fused model by 1.00 percentage point on the same folds. The paired interval captures prompt sampling within this development comparison and is subject to method-selection effects.

[Full smoke report](../reports/smoke_final_report.md) · [Group comparisons](../reports/smoke_model_comparison.csv) · [Robustness](../reports/smoke_robustness_results.csv)
