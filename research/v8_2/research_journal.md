# V8.2 research journal

## 2026-12-12 — Notebook intelligence checkpoint

- Created the V8.2 branch from `f7915d9`; existing user modifications were preserved.
- Parsed the eight supplied notebook JSON files without executing cells; the specifically requested `(1)` filename was not present, so the supplied unnumbered directory copy was used and recorded.
- Extracted `%%writefile` modules into a local reference-only directory with hashes; reviewed the active L24, Native Q8, GSQ and class-tagged GPT code paths.
- Confirmed shared source lineage across the notebook family and found preview `FAST_COMMIT` paths that bypass full model inference.
- Downloaded only the small class-tagged adapter/head and CL1 OOF audit materials for static review; did not deserialize CL1 `.pt` checkpoints or run third-party code.
- Replayed the class-tagged logistic head against eight publisher-supplied reference feature rows: max probability difference was 0.0. This is a head transform check, not model inference.
- Audited CL1 prompt fold assignment and selected checkpoint metadata. Since per-fold validation labels selected the stored checkpoint, its OOF replay is exploratory and optimistic.
- Kaggle submissions history reverified V7 submission `59707527` at public BA `0.586`.
- No additional neural reader was run on Kaggle in this checkpoint. Newly supplied trained readers are held for source rights, metadata conflicts, checkpoint selection bias or inaccessible files. V7 remains champion.
- Added isolated feature/mass-preservation helpers and six passing tests; Ruff passes.

### Decision

Do not submit or launch large-reader inference yet. Next eligible step is to resolve class-tagged panel source provenance and applicable output terms, or obtain an inference artifact with clear source rights and a leakage-safe evaluation/deployment recipe. Then run its genuine model path on a private Kaggle GPU diagnostic; do not substitute the saved head check for that run.
