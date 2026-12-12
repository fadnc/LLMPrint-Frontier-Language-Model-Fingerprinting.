# V8 checkpoint report — 2026-12-12

## Verified production baseline

Kaggle history confirms submission **59707527**, notebook `fad1928/llmprint-v7-two-stage-qwen3-lora` version 5, at public balanced accuracy **0.586**. V7 remains the production champion. Its official-train-fitted adapters do not provide an unbiased OOF evaluation on the official training rows.

The competition accepts notebook submissions with internet disabled and a nine-hour execution limit. The authenticated account is `fad1928`. The last recorded quota query was at 2026-12-11 22:19 UTC and reported zero remaining that day; the CLI submission-history command does not expose a fresh quota counter. No V8 submission has been attempted because no V8 candidate has passed promotion gates. The quota is therefore recorded as stale/unverified, not as a current count.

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


## Official-only ModernBERT OOF experiment

Kaggle kernel `fad1928/llmprint-v8-modernbert-oof-train` version 1 completed the official-only five-fold training in 1,372.66 seconds. It used `answer-ai/modernbert/Transformers/large/2` (Apache-2.0 base), 2 fixed epochs, effective batch 16, maximum length 512, and no external response data. Every validation fold held out 30 `prompt_id` groups; prompt overlap was zero. One fold had 29 rather than 30 `claude-fable-5` rows because the official class has 149 examples.

| Metric | Grouped OOF result |
|---|---:|
| Balanced accuracy | 0.2241 |
| Macro F1 | 0.2189 |
| Top-2 class-balanced recall | 0.3905 |
| Top-3 class-balanced recall | 0.5313 |
| Provider accuracy | 0.5969 |
| Log loss | 2.2373 |
| Brier score | 0.8598 |
| 10-bin ECE | 0.0199 |
| Prompt-group bootstrap 95% percentile interval | 0.2078-0.2407 |

Fold balanced accuracy ranged from 0.1391 to 0.2852. The model was better at provider than exact model attribution; its weakest class recalls were Claude Opus 4.8 (0.073) and Claude Fable 5 (0.101), while Gemini 3.8 Flash (0.373) and Claude Opus 5 (0.360) were strongest. The low ECE does not compensate for weak discrimination. This result is from a single grouped split seed on the repeatedly used official corpus, not independent generalization evidence.

Peak GPU allocated memory across folds was 9.23 GB, peak reserved 9.87 GB, and peak observed RSS 1.78 GB. Two T4s were attached but only `cuda:0` was used. The fold checkpoints remain attached to the private Kaggle kernel; only the 201 KB OOF probability archive, alignment table, metrics and manifest were downloaded.

This classifier is rejected as a standalone competition candidate. It is not blended with V7: V7 has no valid OOF predictions for these rows, so complementarity and stacking weights cannot be measured without leakage. Do not compare this 0.224 grouped metric directly with V7's 0.586 public score. V7 remains the production champion.

Detailed row alignment, hashes, fold metrics, per-class recall, provider metrics and confusion matrix are in `reports/v8/modernbert_oof_summary.json` and adjacent `modernbert_oof_*.csv` files. Raw predictions and the Kaggle training log are in `research/v8/training_output/`.

## Public L24 reader OOF artifact audit

The public `kaushikkaushik/ntl-honest-oof-l24-readers` dataset contains five-fold log-probability tensors for q14v5, q8v5, and ll8v5. IDs and class order match the official training file exactly; all tensors are finite with shape 5 × 2,699 × 18. The dataset metadata declares Apache-2.0; the referenced adapter dataset metadata declares MIT.

The published extraction script infers each prompt's held-out adapter by selecting the fold with the lowest mean log probability on that prompt's true labels. That is label-informed fold recovery. The inferred mapping happens to match exactly, for all three readers and all 150 prompt groups, a sorted-prompt NumPy seed-0 round-robin assignment documented by a separate public LoRA24 training notebook. However, that separate notebook does not establish that the q14v5/q8v5/ll8v5 adapter files were produced by that exact trainer, and the original adapter training source/fold manifest was unavailable. This match is useful forensic evidence but does not remove the label-informed reconstruction issue.

Replaying the array under that candidate mapping gives exploratory BA 0.6346 (q14v5), 0.6146 (q8v5), 0.5968 (ll8v5), and 0.6428 for a geometric 3:2:1 blend. These are explicitly **not accepted as valid OOF results** and were not used to select or submit a model. They do not establish complementarity with V7. The adapter card says it used official training data plus unspecified accumulated external data, so source-level usage rights also need review before a deployment decision.

The complete audit, archive hashes, exact mapping caveat, and reproducible script are in [l24_oof_forensic_audit.md](l24_oof_forensic_audit.md) and [audit_l24_oof.py](../../scripts/v8/audit_l24_oof.py). The downloaded Apache-2.0 companion package and notebook are under `research/v8/references/l24_oof/` with their original attribution.

## Eligibility and evaluation limits

The attached encoder dataset declares Apache-2.0, but its released full checkpoints were trained using an external pool of 45 sources with mixed licenses and unresolved source-use questions in the available audit. Its public package contains no fold-specific checkpoints or verifiable OOF predictions. Therefore:

- We do not use the package to report official-train validation scores.
- We do not promote it to competition inference until applicable source rights are resolved.
- Publisher-reported grouped scores and blend score remain unverified claims.
- The fixed 0.25 ModernBERT integration weight is exploratory and copied from another recipe; it is not selected by valid V8 cross-fitting. The independent official-only ModernBERT reader has valid grouped OOF results but only 0.2241 BA and is rejected as a standalone candidate; no V7 blend was measured.

The V8-A production notebook is a draft only. No V8 reader candidate is qualified, and V7 remains the fallback. The external fine-tuned encoder remains blocked from promotion pending rights review; the integrated run is a private technical diagnostic only.

## Next actions

1. Version 4 integrated runtime passed; no more full Qwen runtime retries are planned.
2. Official-only ModernBERT OOF training completed and was rejected as a standalone candidate.
3. The public L24 arrays have exact IDs/order and a seed-0 fold-mapping match, but their supplied label-informed fold recovery is insufficient for confirmatory OOF claims; obtain the adapter trainer's original fold manifest before using these predictions for selection.
4. Resolve source-level rights for external training records before deploying the public encoders/adapters.
5. Recheck the actual submission quota through a supported current quota source before any submission; current quota is unverified.

## Reproduction artifacts

- Reader runtime notebook: `kaggle/v8_reader_diagnostic/debug_v8_reader.ipynb`
- Integrated diagnostic: `kaggle/v8a_diagnostic/debug_v8_ensemble.ipynb`
- V8-A draft: `kaggle/v8a/submission_v8a.ipynb`
- OOF training notebook: `kaggle/v8_modernbert_train/train_v8_modernbert_oof.ipynb` (Kaggle version 1 completed)
- OOF outputs: `research/v8/training_output/v8_modernbert_oof/`
- Runtime results: `research/v8/kaggle_output/v8_encoder_runtime.csv`
- Artifact manifest: `research/v8/kaggle_output/v8_encoder_manifest.json`
- Integrated run logs: `research/v8/v8a_output/version_1_kaggle_log.txt`


## Additional public OOF evidence

A forensic audit verified the explicit five-fold Qwen3-8B LoRA OOF indices and logits from the Utkarsh artifact: BA 0.5594, macro F1 0.5545, log loss 1.2483. A second Lightning Qwen/encoder package has a verifiable nested prompt-group fold plan, matching official-train checksum and exact row alignment; its nested context-6 BA replays to 0.5716 (calibrated 0.5749). These are local official-corpus validation results from public artifacts, not Kaggle scores. The former still needs source-pool rights review; the latter is batch-context-dependent and neither can be tested for complementary correction against V7 because V7 has no valid OOF matrix. No model is promoted. V7 remains at verified public BA 0.586. See [the audit](public_oof_reader_audit.md) and [metrics](public_oof_reader_metrics.csv).
