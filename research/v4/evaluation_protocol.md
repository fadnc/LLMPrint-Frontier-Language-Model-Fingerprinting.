# V4 evaluation protocol

The established five prompt-grouped folds are the historical comparison. The same official data has already informed model choices. Every V4 result on these rows is exploratory.

Predeclared selection prioritizes the worst paired balanced-accuracy delta against B across the original, topic-held-out, incomplete-batch, length and class-shift environments. A deployment candidate must improve mean balanced accuracy, have a positive paired 95% lower bound on ordinary grouped evaluation, lose no more than one point to B in any primary environment with adequate class support, and pass independent batch invariance. In ties, prefer fewer dependencies. The leaderboard is reserved for deployment confirmation.

Use fold-local fitting for all learned transformations. Batch stress simulations sample only held-out rows, use IDs and labels exclusively to construct conditions and measure outcomes, and pass only text-derived matrices to inference. Simulations estimate sensitivity to the selected shifts. They cannot identify the competition's hidden distribution.

Original probabilities can be reused for row-independent classifiers. Recompute graph-dependent scores on each changed batch. Repeated, nested and topic-held-out evaluation require fresh fitting, and source holdout requires source-specific training provenance. Record missing measurements explicitly.
