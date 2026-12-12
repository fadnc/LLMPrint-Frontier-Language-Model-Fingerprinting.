# Multi-depth reader architecture review

## L24 family

The examined `l24_predict` path loads a base transformer, limits executed decoder depth (`keep`), loads one or more LoRA adapter directories, and temporarily merges each adapter's low-rank updates into matching module weights for feature extraction. For each passage it obtains hidden states and pools the vector at the last unmasked token at layers 2, 4, 6, 8, 12, 16, 20 and 24. Per-layer LayerNorms precede concatenation and plain/centered linear heads. Adapter logits can be averaged with declared adapter weights. A centered branch subtracts same-group means, so it is transductive and is not equivalent to independent single-passage inference. Gaussian heads are an additional learned stage.

The full execution also includes truncation, tokenizer selection, optional dual-device model copies, a concurrent batch consistency probe, and fallback inference. These details affect numerical and runtime behavior. Exact model paths and adapter revisions are runtime attachment metadata, not fully recoverable from a code excerpt alone. The notebook's `FAST_COMMIT` path bypasses the actual readers and is not evidence of model execution.

## Native Q8

`NativeQ8` uses a Qwen3-Embedding-8B base with 36 transformer layers, selected depths `(3, 6, 9, 12, 18, 24, 30, 36)`, last-token pooling, LayerNorms, and two linear 18-class heads. It installs rank-16 LoRA branches in q/k/v/o/gate/up/down projections across all 36 layers; a scale factor of 2.0 is applied in the forward path. Five safetensors fold states provide the trainable parameters. Two-GPU mode splits the layer stack after layer 16; single-GPU mode keeps it whole. Text is instruction-prefixed and divided into overlapping/continuation windows at 512 tokens. The model's `centered` head depends on supplied groups and therefore must be separately evaluated from its independent `plain` head.

## Comparison to V7

V7 is the verified two-stage Qwen3 8B+14B LoRA production recipe, not a multi-depth model. Its public score is 0.586 (submission 59707527). The supplied L24/native code has a larger and differently pooled representation, but no valid V7-aligned OOF probabilities exist, so complementarity cannot be established from V8's archived scores. Published L24 OOF predictions remain forensic-only due to label-informed fold recovery and unresolved training-source provenance in the V8 audit.

## Deployment decision

No L24/native adapter is currently qualified for Kaggle execution. A standalone reader requires pinned, eligible base and adapter versions, source-use rights, verified fold-state correspondence and an independently valid evaluation recipe. The Native Q8 code uses safetensors for fold trainables, but that alone does not settle the dataset's license or training-data rights. GSQ is deferred because the displayed model name conflicts with the 64-layer/5120-hidden code contract, and its custom kernel and quantization lineage are unresolved.
