# LLMPrint contributor instructions

## Engineering

- Inspect affected code and Git status before editing. Work incrementally, explain major architectural decisions, and keep edits in scope.
- Follow PEP 8. Use modular Python, type hints, meaningful docstrings, and pathlib. Share implementation in src/llmprint across notebooks and scripts.
- Drive experiments from versioned configurations. Use relative paths and support Windows, Linux, and Kaggle offline execution.
- Surface errors, run relevant tests, update affected documentation, and maintain a daily development log.

## Machine learning

- Use five shuffled StratifiedGroupKFold folds grouped by prompt_id for official data. Verify zero prompt overlap and report class coverage. Never use random row splits as primary validation.
- Fit every learned transform exclusively on training folds, including vectorizers, scalers, and feature selection.
- Preserve original punctuation, formatting, whitespace, and linguistic characteristics. Treat length as a potential confounder. Exclude identifiers and provenance from prediction.
- Use balanced accuracy as primary metric. Report macro F1, per-class recall, and confusion matrices. Save out-of-fold predictions with explicit class order.
- Never access or reconstruct hidden test labels or optimize solely against the public leaderboard.
- For external data, group related prompts by ancestry and verify eligibility and cross-source leakage before use.

## Research and execution

- Record hypotheses before runs and record successful and unsuccessful experiments with reproducible configurations.
- Separate observations from interpretations. Investigate prompt and topic generalization, report results by passage length, and run ablations.
- Report limitations and potential confounders. Use verified citations and measured results.
- Obtain explicit user approval before starting a subsequent development phase.
