# V9 encoder rights review

## Status at V9 start

The previous V8 review found standalone ModernBERT-large and DeBERTa-v3-large inference diagnostics, plus an integrated V7 + ModernBERT runtime rehearsal. Their runtime work is reusable and will not be repeated without a code or environment change.

The package `nuridudak/ntl-two-stage-encoders` declares Apache-2.0 at the package level. The published fine-tuned encoder checkpoints were trained on a 45-source pool whose row-level source-use rights and exact records were not resolved in the V8 audit. That source issue is distinct from the encoder base-model licenses, inference eligibility, and redistribution rights. It remains held pending source-level evidence. The public package has no verified training fold checkpoints or valid OOF probabilities. No encoder is blended with V7 yet.

V9 will continue ATLAS work independently. Any encoder inference use will be reconsidered only after the previous source-rights blocker is documented with primary evidence. Existing V8 runtime figures are recorded in `reports/v8/final_report.md` and `reports/v8/kaggle_output/v8_encoder_runtime.csv`.
