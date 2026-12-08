# Architecture

Keep I/O in data, deterministic transformations in preprocessing and features, estimator definitions in models, and fold orchestration in training. Evaluation computes metrics and inference loads versioned artifacts. Notebooks call these modules as implementation becomes available. Configuration paths resolve from the repository root for local commands.
