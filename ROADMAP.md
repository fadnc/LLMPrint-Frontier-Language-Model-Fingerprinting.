# Development roadmap

Each subsequent phase requires explicit user approval.

## Phase 0 — Repository initialization

- Dependencies — Existing repository.
- Deliverables — Structure, environment, documentation, and research planning.
- Completion — Phase 0 checks and report completed.

## Phase 1 — Dataset audit

- Dependencies — Phase 0 and official data access.
- Deliverables — Schema, missing values, duplicates, prompt-model coverage, class distribution, passage lengths, and manual same-prompt comparisons.
- Completion — Publish audit with findings and unresolved data issues.

## Phase 2 — Validation and classical baselines

- Dependencies — Phase 1 audit.
- Deliverables — Grouped folds, random and majority baselines, character and word TF-IDF, logistic regression, and linear SVM.
- Completion — Verify group isolation and register reproducible scores and out-of-fold predictions.

## Phase 3 — Stylometric fingerprinting

- Dependencies — Phase 2 folds and baselines.
- Deliverables — Linguistic, punctuation, formatting, readability and lexical diversity features, CatBoost, LightGBM, importance and ablations.
- Completion — Measure incremental gains and confounders with shared folds.

## Phase 4 — Neural representation learning

- Dependencies — Phase 2 folds, compute, eligible weights.
- Deliverables — Frozen embeddings, DeBERTa and RoBERTa fine-tuning, and regularization.
- Completion — Compare frozen and fine-tuned encoders with recorded resource use.

## Phase 5 — Advanced research

- Dependencies — Classical and neural baselines.
- Deliverables — Hierarchy, multitask learning, supervised contrastive learning, prompt invariance, and external data eligibility.
- Completion — Test registered hypotheses on unseen prompts and document external data checks.

## Phase 6 — Ensemble optimization

- Dependencies — Comparable out-of-fold probabilities.
- Deliverables — Calibration, blend weight optimization, and class-specific error analysis.
- Completion — Evaluate blends with selection and assessment separated.

## Phase 7 — Final submission and research reporting

- Dependencies — Selected model and offline assets.
- Deliverables — Offline inference, notebook validation, schema checks, runtime benchmarking, final ablations, research report and portfolio documentation.
- Completion — Pass a full offline rehearsal and document limitations.
