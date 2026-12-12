# Class-tagged GPT sibling likelihood

## Method extracted from public code

The public component uses Qwen3-4B-Base with a rank-16 LoRA adapter, alpha/r scaling of 2, and adaptations to seven projections across all 36 decoder layers. Each eligible text is evaluated four times under prefixes `Model: {class}\n`, for `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, and `gpt-5.6-terra`. The public code caps passage tokens at 288 and skips texts below 16 tokens. Causal scores are collected only for passage tokens; prefix and pad labels are masked. The implementation checks the adapter SHA-256 and saved reference token/features/probabilities before producing features.

For each passage-token position, the four tag log probabilities are centered by their mean. The 54-vector comprises 12 per-tag summaries (mean, standard deviation, five quantiles, means over the first 16/32/64 tokens, mean over the second half, and winning-token fraction: 48 total) plus six standardized pairwise mean log-likelihood differences. A standardized multinomial logistic head returns conditional probabilities over the four GPT classes. Integration redistributes probability only within the GPT subset: the public recipe combines the base GPT log probabilities with `0.5 * log(p_head)` and leaves the other 14 classes untouched.

`src/llmprint/v8_2/class_tagged.py` implements the feature-summary and mass-preserving operations as small auditable utilities; it does not include or run third-party model code.

## Reported evidence and limitations

The publisher reports a four-class conditional head BA of 0.672, a reference-stack conditional BA of 0.713, and 0.748 after the `0.5` combination. The publisher also reports a full-task gain of 0.0067 and a public score of 0.733. These are author-reported values, not LLMPrint replications. The head is fitted using official GPT training passages, while the LoRA is described as trained on 34,760 passages from 39 public community datasets organized as 8,690 matched four-way prompt panels. The report states the official competition text was excluded from the LoRA training pool. These provenance statements have not been independently verified at record level.

## Rights and execution status

The public Kaggle dataset API currently declares Apache-2.0, while the downloaded dataset-side writer metadata contains `other`; this discrepancy is preserved rather than silently resolved. The adapter itself is safetensors with SHA-256 `5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171`. The head JSON has SHA-256 `42f0b98462fa97cecfa60871f572b7b47362fa500e5b4a9d96de46565e4ff3f4`; the reference JSON has SHA-256 `950cd9096fbec9c232bb45aea307f601d40ab99955b1f400d316e9ad8e00f85f`.

The reported training corpus includes outputs labelled as OpenAI GPT variants. OpenAI's current Services Agreement has a restriction on using Output to develop competing AI models, with a defined exception for classification models that are not distributed or commercially available. Whether the particular source records, dataset publication, Kaggle competition use, and private notebook inference fall within the applicable agreements/exception is not established by the source list. Therefore this report does not make a legal conclusion; production inference is held pending exact source terms and a documented eligibility determination. No adapter/base model inference has been run.

## Next evaluation if cleared

Use fixed-strength mass-preserving correction first, with the public value 0.5 as a predeclared exploratory baseline. Compare conditional GPT performance and full 18-class changes only on genuinely aligned OOF or untouched eligible data. Since V7 lacks valid OOF probabilities, do not learn a fusion weight on V7's official-training rows. The previously opened external Claude lockbox provides no evidence for GPT. Preserve exact token ordering, causal shift, pad mask, prefix boundary, truncation, model revision and feature ordering in any future extractor.
