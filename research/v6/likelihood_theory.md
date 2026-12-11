# Likelihood attribution: scope and controls

Token likelihood under an open model can provide useful sibling-model features, but it is not the actual likelihood under a closed target model. For two candidate score models A and B, per-passage differences such as mean token log probability, entropy, rank, and beginning/end score summaries can be used by a fold-local discriminative head. Their value must be measured conditional on the GLM sibling pair and again after integration into the 18-class classifier.

The PB115 dataset provides 61 paired-token features per official passage. The direct `flash_features.csv` and `glm53_features.csv` files each have 2,699 unique IDs; the paired parquet has 2,699 rows and 61 features. The feature IDs align in source row order with official `train.csv`. These checks establish data alignment, not the exact model checkpoint/revision, the extraction implementation, or upstream selection history.

For a specialist that only redistributes existing GLM mass, let `m = p(glm-5.3) + p(glm-5.3-flash)` and let `q` be a calibrated two-class likelihood estimate. The specialist update is constrained to the two GLM entries and preserves `m`; changes to `m` require a separate experiment. Any fusion coefficient must be selected on training-only or nested data, never the final evaluation split.

Public author-reported conditional GLM results are not equivalent to full 18-class balanced accuracy. Selective queue performance is also batch-dependent and must be tested under incomplete, imbalanced and singleton inputs.
