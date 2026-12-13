# V9 research journal

## 2026-12-13 — V9-C competition result and handoff

- Authenticated Kaggle history returned V9-C submission `59795450` as COMPLETE with public balanced accuracy **0.605**.
- This is +0.018 over V9-A (`59774444`, 0.587) and +0.019 over V7 (`59707527`, 0.586). V9-C becomes the highest verified public candidate; V7 remains pinned as immutable rollback.
- This score establishes a successful full hidden-test rerun. Kaggle's CLI response does not expose the full rerun runtime or peak resource use. The earlier three-visible-row run remains only a smoke test.
- The result does not identify which added component caused the gain: V9-B was not submitted, V7 has no aligned OOF matrix, and V9-C uses a fixed exploratory blend. Public score is not an independent internal validation estimate.
- Reviewed the previously missing screenshot after it appeared in the workspace. It shows a 556.85 GB mounted set including Open Pool, supplementary generation pools, reader artifacts, and GLM shards. These are overlapping inputs, not automatically independent datasets; the strict V6 corpus audit still admits 21,386 rows across eight labels and leaves 470,154 rows quarantined/evaluation/duplicate citations.
- V10 should test the marginal value of legally admitted, class-covered external sources with fold-specific readers and source-held-out evaluation. Do not treat pool size or attachment size as evidence of predictive value. The GLM mirror collection remains on hold pending artifact rights and provenance.
- Target 0.700 remains aspirational; current best verified public BA is 0.605.

## 2026-12-13 — V9-B/C execution checkpoint

- Verified V9-A submission `59774444` at public BA 0.587; V7 remains the immutable production fallback at 0.586.
- Reassessed encoder eligibility as separate fields: the Kaggle package declares Apache-2.0; competition rules allow public pretrained models; the publisher's 45-source training-pool provenance is not fully independently verified; no redistribution or new training is performed. Full-data encoders remain ineligible for official-row OOF claims.
- Built V9-B (V7 + ModernBERT + DeBERTa) and V9-C (V7 + both encoders + ATLAS) from the pinned existing inference implementations. The recipes use fixed exploratory log-probability weights and preserve V9-A's fixed ATLAS blend in C.
- Private Kaggle genuine inference passed: B v1 ran 3 visible rows in 287.21 s; C v1 ran 3 visible rows in 352.85 s. Both checked all model artifact hashes and class mappings and emitted valid `id, model` Parquet. Visible outputs are not accuracy evidence.
- Submitted V9-C as `59795450`; status PENDING at checkpoint. V9-B was not separately submitted due to the two-candidate V9 round limit (V9-A and V9-C).
- Static notebook AST, CSV/JSON structure checks, Ruff, and six V9 unit tests passed.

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
