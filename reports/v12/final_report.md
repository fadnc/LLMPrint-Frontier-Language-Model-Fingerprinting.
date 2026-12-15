# LLMPrint V12 research checkpoint

Date: 2026-12-14 (IST)  
Branch: `research/v12-neural-likelihood`  
Base checkpoint: `a585a676`  
Production champion retained: V9-C, public BA 0.605, submission 59795450.

## Summary

V12 completed a genuine full-corpus hidden-state and next-token-statistics extraction
with the unchanged Qwen3-8B-Base checkpoint. The frozen multi-depth probes and the
reference-likelihood classifier did not improve on archived V5 OOF under the same
seed-42 prompt-grouped folds. The best individual depth scored 0.4049 BA; the
multi-depth PCA probe scored 0.3786; reference-model likelihood alone scored 0.1545.
V5 OOF scored 0.4297 on the identical rows and folds. These are development-corpus
results and are not independent external confirmation.

An official-only QLoRA pilot completed on one untouched outer prompt-group fold,
with checkpoint selection on an inner grouped split. It scored **0.2667 BA** and
**0.2497 macro F1**, versus **0.4259 BA** and **0.4217 macro F1** for archived V5 OOF
on the exact same 540 rows and 30 prompt groups. The paired prompt-bootstrap delta
was **-0.1593** (95% interval **[-0.2056, -0.1111]**). QLoRA provider accuracy was
0.6759 versus 0.7500 for V5; top-2 was 0.4722 versus 0.6259; top-3 was 0.6315 versus
0.7722. It corrected 66 V5 errors but introduced 152. Log loss was 1.9508 versus
1.7226. This is a clear negative one-fold result; we reject this recipe and will not
spend quota on the other folds.

## New extraction and evaluation

The official file checksum is
`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`; 2,699 rows,
150 prompt groups and 18 classes were verified. The selected 1-based depths were
1, 6, 11, 16, 21, 26, 31 and 36 from the 36-block model. Each depth was pooled by
masked mean, last nonpadding token, first-quarter mean and last-quarter mean. Causal
likelihood summaries use shifted targets and bounded vocabulary reductions. The
cache holds 2,699 x 8 x 4 x 4,096 fp16 pooled values plus 31 likelihood columns.

| Probe | Grouped BA | Macro F1 | 95% prompt-bootstrap BA interval |
|---|---:|---:|---:|
| Layer 6 mean pooling (best of eight; exploratory) | 0.4049 | 0.4032 | [0.3864, 0.4241] |
| Mean-pooling multi-depth PCA + logistic regression | 0.3786 | 0.3794 | [0.3601, 0.3967] |
| Equal probability mean across eight layer probes | 0.4034 | 0.3992 | [0.3841, 0.4227] |
| Final-layer last-token probe | 0.3134 | 0.3120 | [0.2974, 0.3286] |
| Qwen3-8B-Base reference-likelihood probe | 0.1545 | 0.1369 | [0.1411, 0.1680] |
| Archived V5 OOF on same rows/folds | 0.4297 | 0.4224 | Not recomputed here |

The layer-6 vs V5 paired prompt-bootstrap delta was -0.0248, 95% interval
[-0.0455, -0.0033]. Multi-depth PCA delta was -0.0511 [-0.0700, -0.0307], likelihood
delta was -0.2752 [-0.2978, -0.2521], and the equal layer ensemble delta was -0.0263
[-0.0463, -0.0055]. These intervals reuse the official development prompts; they are
not independent-sample intervals. The layer-6 result was selected after comparing
eight depths, so its interval is post-selection and optimistic.

Additional fold-local head ablations gave 0.3734 BA for per-depth L2 normalization,
PCA-128 and logistic regression; 0.2745 for shrinkage LDA; and 0.2434 for a small
PCA-MLP that did not converge within the configured 180 epochs. Individual subsets
of likelihood NLL, entropy and rank features scored 0.1404, 0.1282 and 0.1249 BA.
Full rows are in `cached_head_ablation.csv` and `likelihood_feature_ablation.csv`.

## Compute and implementation

The eight-depth pooled cache uses 675 MiB. Extraction took 520.4 seconds; recorded
peak allocated CUDA memory was 8.79 GB, reserved CUDA memory 9.85 GB, and process RSS
2.83 GB. The cache and audit manifest are under ignored `artifacts/v12/`; hashes are
recorded in `qwen_extraction_audit.json` and `execution_manifest.json`.

`src/llmprint/v12/features.py` implements masked pooling and causal likelihood
statistics. Four focused unit tests pass, covering selected depths, left/right
padding, causal shift and padding exclusion, and feature schema. Ruff passes for the
V12 source, scripts and tests.

The private Kaggle extraction ran on two Tesla T4 devices with internet disabled.
Its notebook used a consistent class-column order; output analysis explicitly remaps
the archive to canonical `MODEL_LABELS` and verifies IDs, group folds, normalization
and V5 alignment. No locked external cohort or test labels were accessed.

## QLoRA pilot and dependencies

The pilot is a single outer fold (seed 42, fold 0), with an inner grouped split
(seed 1212) used for checkpoint selection. It uses official train text only, Qwen3-
8B-Base revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, NF4 double quantization,
rank-16 LoRA on q/k/v/o projections, max length 384, batch size 1, accumulation 16,
three epochs, gradient checkpointing/clipping, and a 16-step warmup. It completed 162
optimizer updates in 4,588 seconds. Peak allocated VRAM on `cuda:0` was 6.54 GiB
(7.10 GiB reserved), and process RSS was 2.01 GiB. The held-out IDs exactly match
archived seed-42 fold 0. Adapter SHA-256:
`66b13fa378f0b9b29a44089018584a95dc344533a8d8a19067a4e85670165566`. Detailed
metrics and class recalls are in `qlora_fold0_comparison.json`. This remains one
fold, not a complete OOF result.

An unmodified official PyPI wheel was added as a private Kaggle dataset. The final
wheel is bitsandbytes 0.51.0, MIT-licensed, SHA-256
`9ba3e1fdb5744408447501cdd47f65a348fe32701f4e93dc15e4896bff678fe4`; the package
archive contains a CUDA 13.0 binary and passed NF4 quantization preflight. See the
[official PyPI release](https://pypi.org/project/bitsandbytes/0.51.0/) and
[upstream release notes](https://github.com/bitsandbytes-foundation/bitsandbytes/releases).

## V9-C evaluation and runtime

No verified V9-C OOF matrix or fold-specific training exclusions were found in the
bounded review. The 0.605 public score verifies the submitted inference result, not
row-level OOF predictions. The valid comparison available here is archived V5 OOF.
Therefore no V12+V9 accuracy claim is made.

The historical V9-C notebook completed its 3-visible-row diagnostic in 352.85
seconds; that is not a full-size runtime measurement. A separate, private,
offline, runtime-only notebook for 4,000 official passage texts has been prepared at
`kaggle/v12_v9_runtime/`. Its initial push was blocked at the account's two-session
GPU limit; after the QLoRA run exited, the corrected private diagnostic launched as
`fad1928/llmprint-v12-v9c-runtime-only` completed a 4,000-row runtime-only rehearsal
on two Tesla T4 GPUs in 16,480 seconds. ATLAS inference took 14,907 seconds and
dominated runtime. Peak allocated VRAM was 7.95 and 8.71 GiB across the two devices,
and process RSS was 3.26 GiB. The generated Parquet contained 4,000 unique IDs, the
expected columns and all 18 labels. Inputs were cyclically sampled from official
training text, so this run measured no accuracy. The 100-, 1,000- and 6,000-row runs
remain outstanding. The 9-hour runtime budget is not certified for V9-C from current
evidence.

## Decisions

- Keep V9-C as champion and V7 as rollback.
- Do not promote the frozen Qwen probes, likelihood model, or their fixed ensemble.
- Do not fuse with V9-C until row-aligned V9 probabilities are available or an
  independent evaluation is constructed.
- Reject this official-only QLoRA recipe. Its held-out fold score is substantially
  below V5, so do not expand it to five folds or submit it.
- Keep the 9-hour runtime certification open until a 6,000-row rehearsal is measured.
- No V12 candidate has qualified for Kaggle submission; no submission was made.

## Reproduction

From repository root:

```powershell
python scripts/v12/build_qwen_features_notebook.py
kaggle kernels push -p kaggle/v12_qwen_features
python scripts/v12/analyze_qwen_outputs.py
python scripts/v12/run_cached_ablation.py
python scripts/v12/build_qlora_pilot_notebook.py
kaggle kernels push -p kaggle/v12_qlora_pilot
python -m pytest tests/v12 -q
ruff check scripts/v12 src/llmprint/v12 tests/v12
```

See `reports/v12/experiment_registry.csv`, `qlora_attempts.csv`, `gpu_budget.csv`,
and `execution_manifest.json` for run status and artifact lineage.
