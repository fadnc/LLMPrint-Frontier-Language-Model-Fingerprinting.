# V8 research journal

## 2026-12-11/12 — checkpoint 1

### Hypothesis

A bidirectional encoder reader may add complementary signal to the V7 Qwen3
reader and four-view SVC, while remaining inexpensive enough to run after the
large decoder models are unloaded.

### Verified observations

- Kaggle submission 59707527 is V7 notebook version 5 with public balanced
  accuracy 0.586. It remains the production champion.
- Kaggle GPU quota before the integrated run was 15.92 hours remaining.
- A private offline GPU diagnostic loaded ModernBERT-large (395,849,746
  parameters) and DeBERTa-v3-large (435,080,210 parameters) sequentially from
  the published encoder attachment. Both produced finite, normalized,
  correctly aligned 18-class probabilities for the real interactive test.
- Runtime-only batches of 3, 100, 500, 1,000, 2,699, 4,000 and 6,000 passages
  completed. At 4,000 passages, ModernBERT took 39.04 seconds and DeBERTa took
  47.62 seconds. The largest observed reserved VRAM was 4.66 GB; observed peak
  process RSS was 2.86 GB. No accuracy was computed.
- The encoder publisher reports grouped OOF results and a 0.624 public blend,
  but its published inference package contains full checkpoints rather than
  fold-specific models or OOF predictions. We do not treat those claims as
  independently reproduced or as valid official-train evaluation evidence.
- Kaggle submission limits currently show five submissions today and zero
  remaining. Reset is reported at 2026-12-12 00:00 UTC.

### Interpretation and decision

The encoders are computationally feasible as sequential readers. Their released
checkpoints are unsuitable for unbiased official-train scoring because they
were fine-tuned on the full official set. The underlying merged training pool
has 45 named public sources and mixed source licenses; the V6 source audit
shows many sources still have route or original-rights questions. Therefore
the encoder package is not promoted for competition use until the applicable
source-rights assessment is resolved. The current integrated V7+ModernBERT
run is explicitly a runtime-only rehearsal and makes no accuracy claim.

### Active work

Run the exact V7 pipeline plus ModernBERT on 4,000 label-free synthetic inputs
to validate the integrated memory/runtime path. The test labels are excluded
from the inference frame and no score is calculated. If the public-pool source
rights remain unresolved, proceed with an official-only cross-fitted
ModernBERT experiment using the Apache-2.0 pretrained base model instead of
submitting the externally adapted checkpoint.

### Integrated V7 + ModernBERT diagnostic update

- Run 1 stopped after the V7 Qwen stages (8B 641 s; 14B 1,413 s) at a tokenizer-config digest guard. The local expected SHA-256 had 62 characters; the actual digest in the prior successful reader manifest had 64. No ModernBERT stage or ensemble output was produced.
- The expected digest was corrected from the manifest and the production and diagnostic notebooks were statically validated. A second version was submitted before a local source-fragment serialization issue was detected; it is still running. The local notebook was reconstructed from the valid production cell, now passes AST and nbformat validation, and must not be confused with the source already running remotely.
- Submission quota remains exhausted (0 of 5 remaining today). V7 remains champion; neither run computed accuracy.

- Remote inspection of pushed version 2 showed its encoder cell is a single comment (zero newlines) due to source-array serialization. The run cannot execute ModernBERT. This was identified by pulling the exact version from Kaggle; do not treat its eventual success status as an integrated-reader pass.

- Integrated run 3 loaded both Qwen readers, then the ModernBERT stage failed at row-sum validation. Root cause: `scipy.special.softmax` defaulted to `axis=None` and normalized across the full batch. Updated only the V8 notebook copies to use explicit `axis=1` for all matrix softmax calls; the V7 production artifact is unchanged. Three 4,000?18 Sinkhorn numerical stress runs found zero class changes and max probability difference ?4.1e-11 after 100 iterations. This does not establish model accuracy.

- Integrated V8-A runtime run 4 completed after explicit row-wise softmax. Kaggle T4x2 kernel ran V7 8B/14B sequentially and ModernBERT; 4,000 label-free rows took 1,319.38s, with ModernBERT stage 42.81s (load 1.30s). Encoder stage peak was 2.11GB allocated and 12.39GB reserved in the reused process; standalone clean-process reserved peak was 2.86GB. Parquet readback passed all ID/schema/label checks. 88/4000 diagnostic labels differ from the V7-only smoke run; this is not accuracy evidence. No further integrated retries are planned.
