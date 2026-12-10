# Specialist design

Fit regularized logistic heads on cached independent LUSR and LUAR vectors inside each outer training partition. The provider arm predicts only among sibling labels and blends 30 percent of the conditional classifier into the original V4 allocation while preserving provider mass.

For pair selection, cross-fit a training-only combined frozen linear probe in five inner groups. Count symmetric error frequencies and select the top seven pairs in each outer training partition. Deploy a pair correction only when the two labels are the current passage's top two. Blend the conditional pair probabilities at 30 percent and retain their total original mass. Each passage can trigger at most one correction. This removes conflicting pair updates and preserves the scores of all other labels. This experiment measures calibrated local pair decisions rather than learning a separate listwise ranker.

[Specialist metrics](../../reports/v5/specialist_results.csv) [Pairwise metrics](../../reports/v5/pairwise_results.csv)

The lightweight learned ranker uses only inner cross-fitted frozen-probe probabilities, canonical candidate label indicators and their combined probability. It trains on top-two cases that contain the true label. At inference, blend only when the unordered V4 and proxy top-two pairs agree. The same fixed 30 percent weight preserves pair mass. This arm tests whether cross-fitted conditional probability calibration helps beyond pair-specific heads.

## Pooled specialist candidate

The pilot code builds a 64-hidden-unit GELU classifier from the already-screened Claude corpus and the official training partition. The production candidate reuses the V4 LUSR pass and applies a fixed 30 percent within-Claude correction. Fitted weights and standardization arrays use an NPZ file. NumPy and SciPy reproduce the training framework's head outputs within 2e-6. No additional encoder or tokenizer is required at inference.

Pooled fitting was selected because its original grouped paired confidence interval was positive and it also improved the alternate topic estimate. The locked Claude cohort is a separate external check. It remains restricted to conditional five-class scoring.
