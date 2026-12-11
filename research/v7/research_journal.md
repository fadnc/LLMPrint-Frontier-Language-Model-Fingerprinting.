# V7 research journal

## 2026-12-11 — Baseline verified and first reader launched

**Observation:** Kaggle competition submissions report V6 submission `59699955` COMPLETE with public score 0.419. It is the verified champion, notebook `fad1928/llmprint-v6-multilayer-claude-cpu`, version 1. V5 remains 0.409.

**Hypothesis:** A large pretrained authorship encoder can add complementary predictive information beyond the small specialist stack.

**Action:** Created `research/v7-large-neural-ensemble` from V6.1 checkpoint `c6a85c0`; preserved existing user changes. Built private Kaggle diagnostic for public UltraBERT-380M with five GroupKFold checkpoints. Static source review preceded execution.

**Run status:** Kaggle kernel `fad1928/llmprint-v7-ultrabert-gpu-diagnostic`, version 1, GPU enabled, internet disabled. Status initially RUNNING. Metrics and runtime are pending retrieval; no performance or deployment claim is made.

**Known caveat:** Public dataset metadata describes possible external training data while the inspected training notebook reads official `train.csv`; provenance discrepancy recorded. The diagnostic's reconstructed GroupKFold and held-fold evaluation will be reported only with split and class-order checks.

## 2026-12-11 — UltraBERT submission scored below champion

**Observation:** Official code submission 59701815, `fad1928/llmprint-v7-ultrabert-neural` v1, scored 0.393. V6 remains at 0.419. Kaggle reported one submission remaining today after this result.

**Decision:** Do not promote or blend UltraBERT based on its provisional 0.897 calculated grouped score. The later checkpoint-by-fold matrix scored all 25 combinations between 0.724 and 0.976, contradicting held-fold exclusion. The public score and lineage evidence invalidate the local calculation for selection.

## 2026-12-11 — Higher-potential public two-stage reader identified

The public two-stage Qwen3-8B/14B LoRA notebook reports 0.592 public score and declares a CC BY-SA 4.0 dataset with attributable source datasets. Its attached base model sources are version-pinned official Qwen3 Apache-2.0 models. The released checkpoints train on the complete official training set, so they are competition-inference candidates but not valid local OOF models. A private path-explicit GPU reproduction is being prepared; its author-reported scores remain unverified.
