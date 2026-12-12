# LLMPrint V9 checkpoint

## Starting point

Authenticated Kaggle CLI version 2.2.5 is logged in as `fad1928`; competition submissions history verifies V7 notebook version 5, submission 59707527, COMPLETE, public balanced accuracy 0.586. The latest `kaggle quota --format json` query (2026-12-12) reports 28.80 GPU hours remaining, refreshing 2026-12-19 UTC. The submission history command does not expose the remaining daily submission count, so that remains unknown.

V9 was branched from V8.2 commit `41cae26` as `research/v9-champion-centric-ensemble`. Existing uncommitted user changes were carried forward and left unstaged.

## Highest-priority reader: ATLAS

The public ATLAS package was found at `josephadamski91/ntl-atlas-qwen3-8b-v1`, dataset version 1. Its package documentation explicitly assigns CC BY-SA 4.0 to the adapter/documentation and Apache-2.0 to code; the Qwen3-8B-Base version is Apache-2.0. The model is pinned to revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; the adapter has expected SHA-256 `29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106`. Its publisher identifies the only training data as all 2,699 official rows, with the verified train-file checksum. As a result it is eligible for inference on the unseen test set but cannot provide honest official-row OOF scores.

The adapter implements source-conditioned causal likelihood using shared LoRA A, label-specific LoRA B, one per-label control embedding and an argmax-product token readout over four temperatures. It evaluates all 18 labels per passage. The package says full FP16 model residency across CUDA devices is required; CPU offload is rejected. The adapter weights were not downloaded into the repository.

A private offline diagnostic notebook is attached to the competition, ATLAS dataset and pinned Qwen base. Version 1 failed on an incorrect mount path. Version 2 exposed a verifier bug: the checksum map is in `atlas_bundle.json`, not `checkpoint.json`. Version 3 had both fixes but was canceled while queued. Version 4 completed successfully: all three visible test passages were scored, producing a finite 3x18 probability matrix with internet disabled. Measured ATLAS stage load time was 50.54 s and prediction time 10.69 s. Process RSS was 1.76 GB; peak allocated VRAM was approximately 7.94 GB per Tesla T4 (two GPUs). These figures are for three rows and do not establish full-scale throughput.

The integrated V9-A notebook version 2 also completed on two Tesla T4 GPUs. It executed the V7 pipeline and the ATLAS adapter, applied the predefined 0.80 V7 / 0.20 ATLAS arithmetic blend, and wrote a valid three-row `submission.parquet` with columns `id, model`. Notebook wall time was 312 s. The sample produced one prediction each for Claude Opus 4.8, GPT-5.6 Sol and Gemini 3.1 Pro Preview. These are predictions for the visible sample, not accuracy measurements. The visible test has only three rows; full-size runtime and public scoring were not measured in that rehearsal. V9-A v2 was submitted as Kaggle submission `59774444`; the latest submission history shows `PENDING`, so there is not yet a score and V7 remains champion.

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

The V9 utility tests passed (6 tests); Ruff passed. Remote three-row inference now passes for both standalone ATLAS and V9-A. The next gate is a full-scale runtime rehearsal, followed by review of whether deployment is justified given that V7 OOF-aligned predictions are unavailable. Actual Kaggle logs for failed versions 1 and 2 are retained under `artifacts/v9/atlas_diagnostic_v1/` and `artifacts/v9/atlas_diagnostic_v2/`; successful outputs are in `artifacts/v9/atlas_diagnostic_v4/` and `artifacts/v9/v9a_v2/`.
