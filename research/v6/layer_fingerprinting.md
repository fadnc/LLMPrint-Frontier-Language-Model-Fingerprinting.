# Frozen LUSR layer fingerprints

The pinned LUSR backbone has 12 RoBERTa transformer blocks and width 768. Investigate post-block hidden states 1–12 with attention-mask mean and position-zero pooling. The embedding table output is outside this comparison. Collect both pooling modes in a single forward pass with the same tokenizer, padding, masks, and 256-token cap. Accumulate sums in FP32 and store pooled FP16 vectors. Keep token-level states in memory for a single batch only.

Compare regularized linear single-layer heads with layers 6+12, layers 3+6+12, PCA and a small MLP. Fit preprocessing on each outer training fold and fit learned fusion from inner group-disjoint probabilities. Diagnostic prompt neighbours exclude the same class. Topic neighbours exclude the same prompt. Source neighbours use class-matched official and external rows. These are representation diagnostics on sampled data.

The conditional specialists share a single pass. The Claude head receives both pooled layers. The Gemini head receives layer 6 and can move only the joint 3.6 and 3.8 mass. The grouped validation compares their joint output with each standalone correction. The joint recipe has no fitted ensemble weights and is eligible only when its original-fold paired interval versus the Claude-only candidate is positive.
