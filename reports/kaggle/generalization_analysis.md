# B versus C generalization

Variant B remains the public-score champion at **0.398**. Variant C scored **0.387**, a decline of 1.1 percentage points on the public leaderboard. These scores establish the observed ordering and do not identify why it changed. The private scores are unavailable.

On 2,699 official training passages from 150 prompts, C gained **0.45 percentage points** of grouped OOF balanced accuracy over B. The paired prompt bootstrap 95% interval was **−1.07 to +1.97 points**. Macro F1 gained **0.52 points** with an interval of **−1.02 to +2.05 points**. These intervals include zero, so the available folds do not establish a reliable classification gain from adding the contrastive head. The bootstrap used 2,000 draws, stratified by fold, resampling whole prompts with shared draws across variants. It conditions on the existing trained fold models. Each fold held out 30 distinct prompts and all 18 classes, with zero prompt overlap against its training partition.

| OOF metric | B | C |
|---|---:|---:|
| Balanced accuracy | 40.23% | 40.67% |
| Macro F1 | 39.72% | 40.24% |
| Provider accuracy | 75.58% | 75.25% |
| Mean maximum probability | 26.98% | 37.87% |
| Log loss | 1.8293 | 1.6714 |
| Multiclass Brier score | 0.7605 | 0.7245 |
| Top-label ECE, 10 equal-width bins | 0.1325 | 0.0307 |

Provider predictions sum class probabilities within each provider. Brier is the mean summed squared class error. C improves all three probability-quality measures in these folds, primarily alongside higher confidence. B and C disagreed on 836 rows (31.0%). B alone was correct on 213 and C alone on 225. Both were incorrect on the remaining 398 disagreements.

C improved recall most for Claude Opus 4.6 and GLM 5.3 Flash (+6.0 points each), while Gemini 3.7 Flash (−7.3), Gemini 3.1 Pro Preview (−6.7) and GPT-6 Astra (−6.7) declined. Provider recall improved for the three smaller providers and decreased for Anthropic, Google and OpenAI. C improved balanced accuracy on two of the five folds and on two of four character-length quartiles. In the shortest bin B/C achieved 32.29%/31.00%. In the longest bin they achieved 46.33%/48.37%.

The official input includes prompt IDs, passage text and author labels. It has no verified prompt-category labels. Category-specific performance remains unavailable. The prompt IDs support grouping and the paired analysis. The cases file records labeled OOF examples by ID, predicted labels and confidence.

- [Per-class recall, confusion counts, provider recall, calibration bins, and fold/length slices](b_vs_c_comparison.csv)
- [Disagreements and directional errors](b_vs_c_disagreements.csv)
- [Paired confidence intervals](paired_prompt_bootstrap.csv)
