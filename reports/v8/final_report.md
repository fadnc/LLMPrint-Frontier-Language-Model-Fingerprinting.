# V8 checkpoint report — 2026-12-12

## Verified production baseline

Kaggle history confirms submission **59707527**, notebook `fad1928/llmprint-v7-two-stage-qwen3-lora` version 5, at public balanced accuracy **0.586**. V7 remains the production champion. Its official-train-fitted adapters do not provide an unbiased OOF evaluation on the official training rows.

The competition currently accepts notebook submissions with internet disabled and a nine-hour execution limit. The authenticated account is `fad1928`. The latest quota query reports five submissions today, 16 lifetime, and zero remaining today; no V8 submission has been attempted.

## Reader diagnostics

A private offline Kaggle notebook loaded the actual ModernBERT-large (395,849,746 parameters) and DeBERTa-v3-large (435,080,210 parameters) 18-class checkpoints sequentially. Label-free passages from the official corpus were used for scaling rehearsals; no accuracy was calculated. The real three-row example also produced normalized class-aligned probabilities.

| Reader | 4,000-row inference | 6,000-row inference | Peak reserved VRAM | Peak observed process RSS |
|---|---:|---:|---:|---:|
| ModernBERT-large | 39.04 s | 65.82 s | 2.86 GB | 1.76 GB |
| DeBERTa-v3-large | 47.62 s | 72.40 s | 4.66 GB | 2.86 GB |

The private notebook completed in 417 seconds. It used one T4 at a time although the kernel was configured with two T4s. Results establish execution feasibility, not predictive complementarity.

## Integrated V7 + ModernBERT runtime rehearsal

Run 1 of private kernel `fad1928/llmprint-v8a-ensemble-runtime-diagnostic` completed the V7 Qwen 8B stage in 641 seconds and Qwen 14B stage in 1,413 seconds, then failed at the encoder artifact guard. The expected tokenizer-config SHA-256 had 62 characters; the successfully recorded artifact digest has 64. This was a notebook checksum-constant error, not evidence of model or accelerator failure. No encoder inference, final ensemble, output validation, or accuracy result was produced by run 1. Run 3 reached ModernBERT after the Qwen stages and failed because SciPy softmax defaulted to `axis=None`, normalizing the entire batch rather than each row; the encoder row-sum assertion caught it. No output ensemble was produced by run 3.

Run 2 was pushed after an incorrect source-array rewrite. Pulling that exact Kaggle version shows its encoder cell has zero newline characters, so the entire cell is a Python comment and ModernBERT is skipped. Version 2 completed in 1,313.56 seconds and produced a 4,000-row `id,model` Parquet output using V7 only. The Parquet readback has exactly 4,000 unique IDs, two columns (`id`, `model`), nonmissing valid labels, and the manifest has no encoder stage. This validates the V7-only runtime harness but not V8-A or the new reader. Version 3 executed ModernBERT but failed because batch-global softmax violated per-row probability normalization. The corrected local notebook is restored from the production cell, uses the 64-character manifest digest, and passes AST and nbformat validation. The corrected V8 notebooks now specify `axis=1` for each 18-class matrix softmax and pass static validation. A local 4,000-by-18 Sinkhorn stress check on three random seeds showed zero argmax changes and maximum probability differences below 4.1e-11 when comparing the previous batch-global scaling with row-wise normalization after 100 Sinkhorn iterations. This is a numerical stability check, not model accuracy. Version 4 completed the repaired integrated runtime rehearsal: V7-only stages plus ModernBERT on 4,000 label-free passages took 1,319.38 seconds total; ModernBERT load took 1.30 seconds and its stage took 42.81 seconds. The manifest reports 2.11 GB peak allocated and 12.39 GB peak reserved on the selected GPU during the encoder stage; this is a same-process peak after the large Qwen stages, not a clean-process ModernBERT memory estimate. The standalone ModernBERT diagnostic remains the clean-process reference (2.86 GB reserved). The final Parquet readback has 4,000 unique IDs, `id,model`, no missing values, and labels within the 18-class taxonomy. Compared with the V7-only synthetic run, 88 of 4,000 diagnostic labels changed. Those are label-free smoke-test differences, not error corrections or accuracy evidence. V7 artifacts remain untouched.

## Eligibility and evaluation limits

The attached encoder dataset declares Apache-2.0, but its released full checkpoints were trained using an external pool of 45 sources with mixed licenses and unresolved source-use questions in the available audit. Its public package contains no fold-specific checkpoints or verifiable OOF predictions. Therefore:

- We do not use the package to report official-train validation scores.
- We do not promote it to competition inference until applicable source rights are resolved.
- Publisher-reported grouped scores and blend score remain unverified claims.
- The fixed 0.25 ModernBERT integration weight is exploratory and copied from another recipe; it is not selected by valid V8 cross-fitting.

The V8-A production notebook is a draft only. No V8 reader candidate is qualified, and V7 remains the fallback. The external fine-tuned encoder remains blocked from promotion pending rights review; the integrated run is a private technical diagnostic only.

## Next actions

1. Version 4 integrated runtime passed; no more full Qwen runtime retries are planned.
2. Complete the running official-only ModernBERT grouped OOF training and inspect all metrics/artifacts.
3. Use cross-fitted predictions to evaluate the independent reader; do not infer V7 complementarity from the external fine-tuned checkpoint.
4. Recheck the external-source rights and current submission quota before any competition submission.

## Reproduction artifacts

- Reader runtime notebook: `kaggle/v8_reader_diagnostic/debug_v8_reader.ipynb`
- Integrated diagnostic: `kaggle/v8a_diagnostic/debug_v8_ensemble.ipynb`
- V8-A draft: `kaggle/v8a/submission_v8a.ipynb`
- OOF training notebook draft: `kaggle/v8_modernbert_train/train_v8_modernbert_oof.ipynb`
- Runtime results: `research/v8/kaggle_output/v8_encoder_runtime.csv`
- Artifact manifest: `research/v8/kaggle_output/v8_encoder_manifest.json`
- Integrated run logs: `research/v8/v8a_output/version_1_kaggle_log.txt`
