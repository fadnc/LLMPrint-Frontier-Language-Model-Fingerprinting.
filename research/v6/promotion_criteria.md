# V6 promotion criteria

A candidate must have an original-fold paired 95% interval with a positive lower endpoint, positive topic-held-out change and no more than one percentage point of degradation on either fresh grouped split. A two-point decrease in a provider's conditional balanced accuracy triggers a review and blocks automatic promotion. Compare calibration and individual class recall manually before selecting a candidate. If multiple arms qualify, prioritize the smallest worst-environment loss, then the original-fold effect and straightforward offline deployment.

Every promoted model requires a fixed recipe before opening the 300-row five-class Claude lockbox. Independent inference, class ordering, complete ID coverage, Parquet validation, CPU/GPU compatibility and full-size benchmarks precede a Kaggle diagnostic. A higher verified Kaggle public score is required to replace V5 in production.
