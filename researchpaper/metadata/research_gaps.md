# Research gaps and publication readiness

## Current assessment

- **Technical report:** suitable after source-backed assets compile and all evidence labels are checked. The manuscript has a coherent history and candid limitations.
- **Preprint:** not yet ready as a strong research contribution. The most concrete result is a verified Kaggle score increase from V1 to V7, but V7 lacks unbiased local OOF evidence and the competition score is one hidden leaderboard result.
- **Workshop:** potentially suitable for a workshop focused on AI provenance or LLM evaluation if the submission centers on the longitudinal evaluation lessons and adds an independent test corpus. Current evidence remains predominantly one reused competition corpus.
- **Full conference paper:** not presently supported. The work needs confirmatory external evaluation, valid V7 reader attribution, and controlled ablations before making broad generalization or architectural claims.

## Minimum additional experiments before submission

1. Reconstruct V7 adapter training data and fold lineage, or train a leakage-safe grouped model with fixed public artifacts and save genuine OOF probabilities.
2. Evaluate V7 and V6 on a new, independently generated/published corpus with exact model identity and non-overlapping prompt ancestry; freeze it before model selection.
3. Isolate V7 components using cross-fitted predictions: lexical SVC, 8B reader, 14B reader, twin centering, and batch marginal normalization. Include class-imbalanced and singleton inference.
4. Compare grouped and topic/source-held-out results with the same examples and report paired prompt-level intervals; correct for repeated model selection or label the estimates exploratory.
5. Reproduce the raw PB115 extractor from verifiable model/tokenizer revisions, or keep likelihood results as a precomputed-feature artifact study. Complete nested base-model refits before reporting fusion as confirmatory.
6. Resolve artifact licenses and model/data terms, provide manifests and checksums, and archive exact deployed versions.
7. Confirm final metrics on a genuinely independent cohort, calibrate probabilities, and evaluate attribution errors and abstention behavior.

## Novelty and evidence

Kumarage and Liu (2023) is a direct prior study: it combines 60 interpretable stylometric variables with RoBERTa representations for attribution among early LLM outputs. LLMPrint must not claim first use of stylometric analysis, feature fusion, or neural authorship attribution for LLMs. Its defensible distinction is the 18-label modern sibling-model competition, grouped/batch robustness history, external provenance audit, and longitudinal deployment evidence; even these are project-specific empirical observations, not yet independent confirmation. The manuscript does not propose LoRA, TF--IDF, LUAR/LUSR, contrastive learning, Sinkhorn normalization, or likelihood scoring as novel. Possible original contributions are the audited longitudinal comparisons, batch replay evidence, provenance workflow, checkpoint-lineage forensic result, and competition score outcome. Each is narrowly scoped to this project and benchmark. The V7 score is not evidence that its individual components cause the gain.

## Publication suitability

The current version can serve as an internally reproducible technical report. Before preprint or workshop submission, validate the references and BibTeX build, review all source licenses, obtain genuinely independent evaluation, and remove unsupported or stale deployment claims. A target venue should be selected only after these gaps are addressed and its live call and page limits are checked.
