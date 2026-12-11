# PB115 likelihood feature lineage

The reference notebook's top-level stage calls both GLM-5.3 Flash and GLM-5.3, loads segmented model files through `ntl-segrun`, and writes per-token score arrays. The inspected runtime emits float32 rows with four values per scored token: target-token log probability, entropy, second moment of log probability, and token rank. It applies a GLM chat prefix and uses llama.cpp-derived segmented execution. Notebook defaults describe IQ3-XXS segments; the PB115 feature archive itself does not identify a pinned model revision, tokenizer revision, converter commit, or runtime build.

The notebook defines two distinct training/inference representations:

1. **54 raw-derived features**: 24 aggregate values for each model plus six Flash-minus-GLM differences. The per-model values include token count, log-probability moments/quantiles, entropy, Fast-DetectGPT curvature, surprise/z and rank summaries, top-k/rank fractions, beginning/ending likelihood, bits per character and tokens per character.
2. **61 paired-token features**: the notebook embeds `v1_token_features.py` as base64 in cell 32. That code reconstructs 13 extra single-model summaries per model (head/tail 32, entropy-stratified summaries, z quantiles) and 35 aligned pairwise summaries from token-index-matched score arrays. The pairwise values include likelihood/rank/z/entropy differences, quantiles and segment means, top-1/top-5 exclusivity, and high-entropy subset statistics.

The complete PB115 table is therefore 54 + 61 = 115 features. The separate Kaggle archive `lumibee/ntl-prefixb-full-115` contains 24-column Flash and GLM CSVs plus a 61-column paired Parquet file, but not the original per-token NPZ arrays or raw model outputs. The runtime reference trains a standardized logistic model and LightGBM ensembles on 115 features, then derives GLM marginal log-odds; PB115 local reproduction in this project instead uses fold-local StandardScaler and balanced logistic regression over the ordered 61 paired features. These are not identical classifiers or extraction pipelines.

Kaggle metadata declares the feature archive CC0-1.0; the three raw checkpoint-segment datasets have unknown licenses. The feature archive's source-generation provenance is not sufficiently documented to assert identical tokenizer/prefix/model settings to the notebook. Consequently, feature-table experiments are reproducible, while raw extraction and quantization sensitivity are blocked pending eligible, pinned weights and the precise runtime/tokenizer lineage.

