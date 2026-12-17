# LLMPrint — Frontier Language Model Fingerprinting

LLMPrint studies whether the text of a passage can identify which of 18 frontier language models wrote it. The project uses [Kaggle's Name That LLM competition](https://www.kaggle.com/competitions/name-that-llm) to evaluate model attribution across six providers.

| Result | Evidence |
| --- | --- |
| Early competition baseline | 0.348 public balanced accuracy |
| V20-R2 competition result | **0.660 public balanced accuracy** (+31.2 percentage points), submission 59978589 |
| V21-C GPU rehearsal | **1,600 passages in 64 minutes 54 seconds** on dual Tesla T4s, with validated prediction and Parquet output |

## Technical contributions

- Designed prompt-grouped evaluation and measured per-class recall and balanced accuracy for an 18-class attribution task.
- Adapted Siddhant Rajhans's public multi-reader architecture. Integrated trained Qwen readers, semantic context grouping, multinomial probability stacking, and selective GPT and Claude likelihood corrections. [Reference architecture](https://www.kaggle.com/competitions/name-that-llm/discussion/767293)
- Built an offline GPU inference workflow with model and label validation. Rehearsed a five-reader ensemble with ATLAS correction, and verified that the output included one prediction per input ID and matched the saved probabilities. Competition scoring for V21-C is pending.

See the [V20-R2 production notebook](https://www.kaggle.com/code/fad1928/llmprint-v20-rajhans-stack/versions/3) for the scored release.
