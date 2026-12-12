# ATLAS Qwen3-8B artifact review

## Decision: eligible for private competition-inference diagnostics

Reviewed artifact: [josephadamski91/ntl-atlas-qwen3-8b-v1](https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1), Kaggle dataset version 1 / dataset ID 12657014. The Kaggle CLI reports a combined `other` license. The package's own `LICENSES.md` scopes that combination: adapter weights and package documentation use CC BY-SA 4.0, while bundled Python files use Apache-2.0. Attribution is to Joseph Adamski (`josephadamski91`), with the dataset URL. The package license says it grants rights held by its contributor; third-party terms remain separate.

The package says the adapter was trained for five epochs on the exact 2,699-row official competition training CSV, SHA-256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`, with no external passages. That digest matches the one independently recorded for the official file in V8.2. This is publisher-attested training provenance; we have not independently rerun its training. Because the checkpoint saw the full official labels, its performance on those rows is in-sample and is not suitable as OOF evidence. This does not bar inference on the unseen competition test passages under the published competition rules.

The base is `Qwen/Qwen3-8B-Base`, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, 36 layers, hidden size 4096, reported Apache-2.0 by the model card. Kaggle model instance `qwen-lm/qwen-3/Transformers/8b-base/1` was retrieved through the authenticated CLI; model-instance version ID 363140, Apache 2.0. The attached Kaggle model package is the intended offline base source.

## Active architecture

The package manifest describes a frozen causal Qwen3-8B base with shared rank-16 LoRA A matrices, source-specific rank-16 B matrices and a learned per-label control embedding. It replaces `q_proj`, `k_proj`, `v_proj` and `o_proj` with explicit source-conditioned linear modules. For each passage, the scorer conditions on each of the 18 source labels, computes causal token log probabilities, applies the published argmax-product readout for temperatures 1, 2, 4 and 8, averages the four score vectors, then normalizes over labels.

Published training settings: seed 17; alpha 32; dropout 0.05; learning rate 1e-4; weight decay 0.01; five epochs; effective batch 128; microbatch 4; maximum length 512; FP16 frozen base and FP32 adapter; gradient clip 1.0. These are publisher-reported checkpoint settings, not a reproduced training run. Checkpoint metadata reports 110 steps and 2,108.34 seconds. Its OOF claim in metadata is not accepted as valid held-out evidence: training manifest indicates the full official file was used.

## Integrity and execution review

The downloaded metadata lists one 462,749,776-byte `adapters.safetensors` file plus package code and manifests. The package supplies file hashes in `atlas_bundle.json` and a separate checkpoint record; a runtime guard pins both manifests and verifies the adapter and every bundle-listed source file before importing the implementation. Only safetensors are loaded. The package inference implementation explicitly expects full-precision Qwen inference distributed across multiple CUDA devices (or one sufficiently large device), and rejects CPU-offloaded model parameters. The diagnostic uses the package's own reviewed `ntl_atlas.model` implementation after hash checks; it does not run `train.py`, install packages, execute a shell command, or enable internet.

The training-source and inference-source manifests contain different `ntl_atlas/model.py` hashes, while the released checkpoint manifest pins the current inference source. The source training archive itself is not part of this dataset. This limits exact trainer reconstruction but does not prevent inference with the released model and its matching inference implementation. We record it as a reproducibility limitation.

## Applicable rules and use

Kaggle's competition overview states that freely and publicly available external data, including pretrained models, is allowed and requires internet-disabled notebook execution within nine hours. The base, adapter and code are attached as public Kaggle inputs; the diagnostic runs offline and includes required attribution. Competition data is identified by its published CC BY-SA 4.0 terms. No external generated responses are used in this artifact.

This review is a project eligibility record, not legal advice. The package's explicit license files and public competition conditions support private diagnostic and competition-inference use; the adapter is not copied into this repository or redistributed.

## Sources

- Kaggle artifact and files: https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1
- Kaggle base model instance: https://www.kaggle.com/models/qwen-lm/qwen-3/transformers/8b-base
- Qwen model card: https://huggingface.co/Qwen/Qwen3-8B-Base
- Competition overview/rules: https://www.kaggle.com/competitions/name-that-llm/overview/description
- ATLAS paper: https://arxiv.org/abs/2610.19583
