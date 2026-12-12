# LLMPrint V9 checkpoint

## Starting point

Authenticated Kaggle CLI version 2.2.5 is logged in as `fad1928`; competition submissions history verifies V7 notebook version 5, submission 59707527, COMPLETE, public balanced accuracy 0.586. The latest `kaggle quota --format json` query (2026-12-12) reports 28.80 GPU hours remaining, refreshing 2026-12-19 UTC. The submission history command does not expose the remaining daily submission count, so that remains unknown.

V9 was branched from V8.2 commit `41cae26` as `research/v9-champion-centric-ensemble`. Existing uncommitted user changes were carried forward and left unstaged.

## Highest-priority reader: ATLAS

The public ATLAS package was found at `josephadamski91/ntl-atlas-qwen3-8b-v1`, dataset version 1. Its package documentation explicitly assigns CC BY-SA 4.0 to the adapter/documentation and Apache-2.0 to code; the Qwen3-8B-Base version is Apache-2.0. The model is pinned to revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; the adapter has expected SHA-256 `29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106`. Its publisher identifies the only training data as all 2,699 official rows, with the verified train-file checksum. As a result it is eligible for inference on the unseen test set but cannot provide honest official-row OOF scores.

The adapter implements source-conditioned causal likelihood using shared LoRA A, label-specific LoRA B, one per-label control embedding and an argmax-product token readout over four temperatures. It evaluates all 18 labels per passage. The package says full FP16 model residency across CUDA devices is required; CPU offload is rejected. The adapter weights were not downloaded into the repository.

A private offline diagnostic notebook is attached to the competition, ATLAS dataset and pinned Qwen base. Version 1 failed on an incorrect mount path. Version 2 reached the reviewed loader after correcting that path, then exposed a local verifier bug: the hash map is in `atlas_bundle.json`, not `checkpoint.json`. Version 3 contains both repairs and remains queued on Kaggle. The V9-A V7+ATLAS notebook version 1 is also queued. Neither has produced outputs yet. Kaggle reports two GPU sessions as the current concurrent-session ceiling when attempting to push the independent reference-likelihood notebook; the available status endpoint returns `QUEUED` for both V9 jobs. No ATLAS prediction has completed yet, so measured runtime, memory, and predictive results are pending. The priority is to retrieve the ATLAS diagnostic output first, then run V9-A. No V9 candidate has been submitted or promoted.

## Other tracks

ModernBERT/DeBERTa rights remain unresolved for the published 45-source training pool. Existing V8 runtime diagnostics are reused rather than repeated. Class-tagged GPT remains subject to its prior source-rights and metadata blockers. V7 has no official-training OOF matrix, so the V9-A 0.80/0.20 arithmetic blend is a predefined exploratory recipe, not an estimated optimal fusion. A standalone Qwen3 reference-likelihood notebook is prepared locally with causal token alignment, padding exclusion, fixed fold-local logistic regression and five prompt-grouped folds; it has not been uploaded or run. Frozen multi-depth features have not run.

## Files and verification

- ATLAS eligibility and architecture: `reports/v9/atlas_artifact_review.md`
- Candidate and runtime records: `reports/v9/candidate_registry.csv`, `reports/v9/atlas_runtime.csv`
- Diagnostic notebook: `kaggle/v9_atlas_diagnostic/diagnostic_v9_atlas.ipynb`
- Core code: `src/llmprint/v9/`
- Builder: `scripts/v9/build_atlas_diagnostic.py`
- Reference likelihood feature code/notebook: `src/llmprint/v9/reference_likelihood.py`, `kaggle/v9_reference_likelihood/reference_likelihood_v9.ipynb`
- Tests: `tests/v9/`

The V9 utility tests passed (6 tests); Ruff passed. Remote inference remains the next gate. Actual Kaggle logs for failed versions 1 and 2 are retained under `artifacts/v9/atlas_diagnostic_v1/` and `artifacts/v9/atlas_diagnostic_v2/`.
