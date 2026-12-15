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
The QLoRA pilot completed one untouched outer seed-42 fold (540 rows, 30 prompt
groups), with checkpoint selection on an inner grouped split. It scored BA 0.2667
versus archived V5 OOF 0.4259 on identical IDs. The paired delta was -0.1593, with
95% prompt-bootstrap interval [-0.2056, -0.1111]. It corrected 66 V5 errors and
introduced 152. The recipe is rejected; no remaining folds will be trained.

After the QLoRA kernel exited, a private V9-C 4,000-row runtime-only rehearsal was
submitted as `fad1928/llmprint-v12-v9c-runtime-only`. Its first attempt stopped in
the added CUDA memory profiler before loading a reader (`Invalid device argument`);
the inference code did not run. The profiler was made best-effort and a corrected
retry was pushed. Kaggle currently reports the retry as `QUEUED`; its latest version
number is not confirmed. It uses official passage text for timing only and computes
no accuracy. Runtime and memory remain pending.
