# V9 research journal

## 2026-12-12 — Champion freeze and ATLAS gate

- Created `research/v9-champion-centric-ensemble` from V8.2 commit `41cae26`; preserved all existing uncommitted user changes.
- Kaggle CLI 2.2.5 authenticated as `fad1928`; submission history reverified V7 notebook version 5, submission `59707527`, COMPLETE, public BA 0.586.
- Current Kaggle quota query returned 29.46 GPU hours and 20 TPU hours remaining, refreshing 2026-12-19 UTC. The supported submission-history command does not show current submission quota.
- Resolved the ATLAS dataset's `other` metadata using its included scope-specific licenses: CC BY-SA 4.0 adapter/documentation, Apache-2.0 code. Verified the attached Qwen3-8B-Base instance metadata and exact revision.
- The ATLAS publisher records only official competition training data, pinned by the official CSV SHA. This permits test inference under the competition's external-model rules but invalidates official-row OOF scoring for the full-data checkpoint.
- Inspected the inference path. It scores every source label using token likelihood and requires full model placement on CUDA; no training or remote model code is invoked.
- Built `AtlasReader`, class-alignment/blending utilities, tests, an offline diagnostic notebook, and a V9-A notebook derived from the unchanged V7 production notebook.
- Kaggle diagnostic version 1 failed with a confirmed dataset mount-path mismatch. Version 2 resolved the mount and then failed on a verifier bug that read `files` from `checkpoint.json` rather than `atlas_bundle.json`. Both are implementation errors; neither reached model execution.
- Version 3 was pushed with explicit mount candidates and complete manifest verification; current status is QUEUED. No ATLAS prediction has yet completed, so no runtime or accuracy is claimed.
- Privately uploaded V9-A version 1, preserving the exact V7 notebook and appending the fixed 0.80/0.20 arithmetic blend. It has not been executed or submitted.
- Implemented causal, mask-aware reference-likelihood feature extraction and tests; prepared a separate Qwen3-8B grouped-OOF notebook with fixed fold-local logistic regression. It has not been uploaded or run while the higher-priority ATLAS diagnostic is queued.

### Decisions

- Preserve V7 unchanged and do not submit V9-A until genuine ATLAS inference and full-scale feasibility are measured.
- Keep the 0.80 V7 / 0.20 ATLAS arithmetic blend as a predefined exploratory recipe; no fusion weights can be learned without aligned V7 OOF predictions.
- Reuse the prior ModernBERT/DeBERTa runtime records; their 45-source rights issue remains unresolved.
- Do not treat the ATLAS package's publisher-reported training recipe or score as independently reproduced.
