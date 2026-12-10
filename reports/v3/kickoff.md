# V3 kickoff

Hypothesis: D and E share errors that concentrate on particular held-out prompts. We tested this on official grouped OOF predictions using a within-fold permutation of shared-error indicators, with 1,000 repetitions and seed 42. This measures clustering rather than attributing it to a prompt category.

Observed prompt-level shared-error dispersion was 0.113; the permutation p-value was 0.6963. The audit covered 2699 passages and 150 held-out prompts.

The V3 baseline and follow-up experiments will use the five frozen prompt-grouped folds. Model selection uses grouped balanced accuracy and paired prompt intervals. Public scores are reserved for deployment comparisons.
