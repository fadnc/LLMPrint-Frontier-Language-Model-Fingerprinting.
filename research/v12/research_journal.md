# V12 research journal

## 2026-12-14 — Frozen Qwen representation and reference likelihood

**Hypothesis.** Intermediate layers from an unchanged Qwen3-8B-Base model may hold
model-specific attribution information complementary to frozen authorship encoders.
Token-level likelihood under the same reference model may add a second signal.

**Run.** Extracted eight depths from the official 2,699 rows, four pooled views per
depth, and causal token statistics. Evaluated fold-local logistic/PCA probes using
the exact seed-42 prompt-group splits and paired V5 OOF IDs.

**Observation.** Best individual layer BA was 0.4049 (layer 6 mean pooling); V5 OOF
was 0.4297. Multi-depth PCA BA was 0.3786. Qwen reference-likelihood BA was 0.1545.
The fixed mean-probability ensemble over layers was 0.4034. All are below the V5
baseline. The selected best-layer comparison is exploratory and post hoc.

**Decision.** Do not promote these frozen features or use them to justify V9-C fusion.
Avoid a second large-reference-model extraction unless a changed hypothesis or
feature-learning pilot provides evidence. Continue with one bounded official-only
QLoRA grouped-fold pilot.

## QLoRA pilot status

The first kernel attempt stopped because the Kaggle image's `bitsandbytes` was older
than Transformers required. An exact MIT-licensed wheel was attached privately, but
the first attachment path assumption was wrong. Recursive mount discovery fixed that.
The 0.46.1 wheel reached NF4 conversion and exposed Kaggle's CUDA 13.0 versus bundled
CUDA 12.x mismatch. Rather than retain an override, a private, unmodified official
PyPI 0.51.0 wheel was attached; its archive contains `libbitsandbytes_cuda130.so`,
and the 64x64 NF4 preflight passed on the Kaggle T4 runtime. NF4 loading of the Qwen
checkpoint then succeeded. The next run stopped before training because the current
Kaggle Transformers `TrainingArguments` rejects `warmup_ratio`; it was replaced with
the equivalent fixed 16-step warmup (about 5% of the planned 324 optimizer updates).
Pilot version 6 is queued. A V9-C 4,000-row runtime-only notebook was prepared, but
Kaggle rejected its push because the account hit the maximum batch GPU session count
of two. Both execution tracks are waiting for a GPU session slot. No training or
runtime result is claimed until those runs complete.
