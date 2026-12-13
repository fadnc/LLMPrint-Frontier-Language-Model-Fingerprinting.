# LLMPrint V9 checkpoint

## Starting point

Authenticated Kaggle CLI version 2.2.5 is logged in as `fad1928`; competition submissions history verifies V7 notebook version 5, submission 59707527, COMPLETE, public balanced accuracy 0.586. The latest `kaggle quota --format json` query (2026-12-12) reports 28.80 GPU hours remaining, refreshing 2026-12-19 UTC. The submission history command does not expose the remaining daily submission count, so that remains unknown.

V9 was branched from V8.2 commit `41cae26` as `research/v9-champion-centric-ensemble`. Existing uncommitted user changes were carried forward and left unstaged.

## Highest-priority reader: ATLAS

The public ATLAS package was found at `josephadamski91/ntl-atlas-qwen3-8b-v1`, dataset version 1. Its package documentation explicitly assigns CC BY-SA 4.0 to the adapter/documentation and Apache-2.0 to code; the Qwen3-8B-Base version is Apache-2.0. The model is pinned to revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; the adapter has expected SHA-256 `29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106`. Its publisher identifies the only training data as all 2,699 official rows, with the verified train-file checksum. As a result it is eligible for inference on the unseen test set but cannot provide honest official-row OOF scores.

The adapter implements source-conditioned causal likelihood using shared LoRA A, label-specific LoRA B, one per-label control embedding and an argmax-product token readout over four temperatures. It evaluates all 18 labels per passage. The package says full FP16 model residency across CUDA devices is required; CPU offload is rejected. The adapter weights were not downloaded into the repository.

A private offline diagnostic notebook is attached to the competition, ATLAS dataset and pinned Qwen base. Version 1 failed on an incorrect mount path. Version 2 exposed a verifier bug: the checksum map is in `atlas_bundle.json`, not `checkpoint.json`. Version 3 had both fixes but was canceled while queued. Version 4 completed successfully: all three visible test passages were scored, producing a finite 3x18 probability matrix with internet disabled. Measured ATLAS stage load time was 50.54 s and prediction time 10.69 s. Process RSS was 1.76 GB; peak allocated VRAM was approximately 7.94 GB per Tesla T4 (two GPUs). These figures are for three rows and do not establish full-scale throughput.

The integrated V9-A notebook version 2 completed on two Tesla T4 GPUs. It executed the V7 pipeline and ATLAS adapter, applied the predefined 0.80 V7 / 0.20 ATLAS arithmetic blend, and wrote a valid three-row `submission.parquet`. Notebook wall time was 312 s. The visible sample predictions are not accuracy measurements. Kaggle submission `59774444` completed with public balanced accuracy **0.587**, compared with V7's **0.586**. This is a +0.001 public-score difference; V7 remains the immutable production release while we test the next candidate.

## Other tracks

The encoder package declares Apache-2.0 and the competition explicitly permits freely available pretrained models. We separate that declared inference permission from the publisher-described 45-source training pool: its complete row-level provenance and every original output-use term have not been independently checked. We use the published weights only under their declared package license and competition rules, without redistributing or retraining them; this provenance limitation remains documented. The full-data-adapted encoders do not provide unbiased official OOF predictions. V7 has no aligned OOF matrix, so B/C fixed weights are exploratory, not estimated fusion weights.

V9-B (V7 + ModernBERT + DeBERTa) completed genuine private inference on three visible rows in 287.21 s. V9-C (V7 + both encoders + ATLAS) completed the same diagnostic in 352.85 s. Both verified pinned encoder files, canonical class ordering, and output schema. V9-C was submitted as `59795450` and later returned public BA 0.605. V9-B was not separately submitted in this two-candidate round. The score confirms a successful full hidden rerun, but the CLI does not expose the hidden-run runtime. A standalone Qwen3 reference-likelihood notebook is prepared but has not run. Frozen multi-depth features have not run.

## Files and verification

- ATLAS eligibility and architecture: `reports/v9/atlas_artifact_review.md`
- Candidate and runtime records: `reports/v9/candidate_registry.csv`, `reports/v9/atlas_runtime.csv`
- Diagnostic notebook: `kaggle/v9_atlas_diagnostic/diagnostic_v9_atlas.ipynb`
- Core code: `src/llmprint/v9/`
- Builder: `scripts/v9/build_atlas_diagnostic.py`
- Reference likelihood feature code/notebook: `src/llmprint/v9/reference_likelihood.py`, `kaggle/v9_reference_likelihood/reference_likelihood_v9.ipynb`
- Tests: `tests/v9/`

The V9 utility tests passed (6 tests); Ruff passed. Remote three-row inference now passes for both standalone ATLAS and V9-A. The next gate is a full-scale runtime rehearsal, followed by review of whether deployment is justified given that V7 OOF-aligned predictions are unavailable. Actual Kaggle logs for failed versions 1 and 2 are retained under `artifacts/v9/atlas_diagnostic_v1/` and `artifacts/v9/atlas_diagnostic_v2/`; successful outputs are in `artifacts/v9/atlas_diagnostic_v4/` and `artifacts/v9/v9a_v2/`.

## V9-B/C completion checkpoint (2026-12-13)

The encoder work had stalled because incomplete provenance for the published 45-source training pool was treated as an automatic prohibition on inference. The review now separates the package's declared Apache-2.0 inference artifact and competition rules from the unresolved row-level provenance caveat. The published weights were used as mounted inference only; they were not redistributed or retrained. Because they were trained on the full official corpus and V7 has no row-aligned OOF probabilities, the B/C blend recipes are fixed exploratory recipes and have no unbiased official validation score.

- **V9-B:** V7 + ModernBERT + DeBERTa. Private Kaggle notebook version 1 ran genuine inference for the three visible rows in 287.21 seconds. Pinned artifact hashes and canonical class order passed; the output parquet schema passed. This is a smoke test, not an accuracy or full-test runtime result. V9-B was not submitted in this round.
- **V9-C:** V7 + ModernBERT + DeBERTa + ATLAS. Private Kaggle notebook version 1 ran genuine inference for three visible rows in 352.85 seconds, passing artifact, class-order, and schema checks. Submission **59795450** is COMPLETE with public balanced accuracy **0.605**.
- **Comparison:** V9-C is +0.018 (+1.8 percentage points) over V9-A's 0.587 and +0.019 (+1.9 points) over V7's 0.586. V9-C is now the best verified public candidate; V7 remains preserved as immutable rollback. These are public leaderboard measurements, not private leaderboard results or prompt-grouped validation scores.
- **Quota:** `kaggle quota --format json` reports 27.10 GPU hours remaining, refreshing 2026-12-19 UTC. Kaggle submission history shows one submission today and four remaining at query time; this is a point-in-time value.

The 0.605 competition score confirms that the full hidden-input path completed for V9-C. Exact full-run runtime and peak resource usage were not exposed by the authenticated CLI query. The three-row diagnostic remains a smoke test, not an accuracy measurement. Because V9-B was not submitted and no aligned V7 OOF matrix exists, this result does not isolate the marginal contribution of ModernBERT, DeBERTa, or ATLAS; the fixed blend has no unbiased internal validation estimate.

## Next phase: V10 data and reader research

The measured public improvement justifies retaining V9-C as the best public recipe while V10 investigates larger, better-covered eligible corpora and fold-specific neural readers. Do not attribute the +0.018 gain to "multiple datasets" alone: V9-C added both encoders and their fixed fusion to V9-A, while the corresponding V9-B candidate has no public score and there are no valid V7 OOF probabilities.

The V6 admitted corpus contains 21,386 Tier A rows but is highly concentrated: 21,005 Claude and 381 Gemini passages, across eight labels. The screenshot's mounted data list includes the Open Pool, supplementary generations, Qwen/reader artifacts, and GLM segments; those are not automatically training-eligible. The GLM mirrors remain blocked pending artifact provenance and rights review. The screenshot file is now present in the workspace and maps to these source families; source-by-source eligibility and overlap must still be checked before any new data is admitted.

First V10 experiment should compare an eligible official-only/frozen baseline against the same fold-specific Qwen reader trained with an audited, class-covered external pool. Use identical prompt-grouped folds, remove cross-dataset near duplicates and prompt-ancestry overlap, balance source and class sampling, and report performance by source-held-out environment. Keep quarantined OpenAI, Google, Z.ai, and ambiguous proxy material out until exact rights and routing evidence support admission. Target 0.700 is an aspirational objective: V9-C's 0.605 is a meaningful improvement, not evidence that 0.700 is assured.
