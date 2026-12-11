# V7 public model review

## UltraBERT-380M

- Kaggle artifact: `pjmathematician/ultrabert-380m-ntl` (dataset ID 12591571).
- Declared dataset license: Apache-2.0. The base model `dmis-lab/UltraBERT-380M` is also published under Apache-2.0.
- Five 18-class safetensors checkpoints are present, each 755,137,636 bytes, with fold-specific config, tokenizer and custom modeling code. Kaggle also lists an offline wheels directory including Transformers 5.16.1.
- The public training notebook at <https://www.kaggle.com/code/pjmathematician/ntl-ultrabert-380m-baseline-train> uses official competition `train.csv`, sorted model labels, deterministic `GroupKFold(5)` by `prompt_id`, fp16/bf16, five epochs, sequence length 512, and exports one fold. The public model card reports fold BA values 0.404, 0.426, 0.357, 0.404 and 0.451, OOF BA 0.408. These are publisher-reported until this diagnostic completes.
- The Kaggle metadata description also says “external data created till now,” which conflicts with the inspected training notebook's shown code reading only the official training file. We do not resolve that discrepancy by assumption. The inference artifact remains suitable for competition-use investigation, while training provenance and OOF validity are assessed against the actual public code and this run.
- Custom remote model code was downloaded and statically reviewed before execution; no network/file/subprocess behavior was found in the inspected model implementation. The notebook has internet disabled and forces local-only loading.

## Scope

This stage runs only UltraBERT. Qwen/LoRA, ATLAS, OLMo2, GLM likelihood and the public queue-ramp ensemble remain unqualified pending separate source/weight/license/runtime review. In particular, the 395.7 GB GLM mirror set remains blocked by unresolved source and license provenance.

## Rules and source links

The competition overview says notebook-only submissions are required, GPU notebooks must complete within nine hours, internet must be disabled, and freely/publicly available external data including pretrained models is allowed: <https://www.kaggle.com/competitions/name-that-llm/overview/description>. The competition data page confirms 2,699 training passages, 150 prompts, three visible test examples and approximately 4,000 hidden test passages: <https://www.kaggle.com/competitions/name-that-llm/data>. The UltraBERT dataset card declares Apache 2.0: <https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl>; the base model card declares Apache-2.0: <https://huggingface.co/dmis-lab/UltraBERT-380M>.
