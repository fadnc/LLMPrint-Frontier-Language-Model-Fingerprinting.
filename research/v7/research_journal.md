# V7 research journal

## 2026-12-11 — Baseline verified and first reader launched

**Observation:** Kaggle competition submissions report V6 submission `59699955` COMPLETE with public score 0.419. It is the verified champion, notebook `fad1928/llmprint-v6-multilayer-claude-cpu`, version 1. V5 remains 0.409.

**Hypothesis:** A large pretrained authorship encoder can add complementary predictive information beyond the small specialist stack.

**Action:** Created `research/v7-large-neural-ensemble` from V6.1 checkpoint `c6a85c0`; preserved existing user changes. Built private Kaggle diagnostic for public UltraBERT-380M with five GroupKFold checkpoints. Static source review preceded execution.

**Run status:** Kaggle kernel `fad1928/llmprint-v7-ultrabert-gpu-diagnostic`, version 1, GPU enabled, internet disabled. Status initially RUNNING. Metrics and runtime are pending retrieval; no performance or deployment claim is made.

**Known caveat:** Public dataset metadata describes possible external training data while the inspected training notebook reads official `train.csv`; provenance discrepancy recorded. The diagnostic's reconstructed GroupKFold and held-fold evaluation will be reported only with split and class-order checks.

## 2026-12-11 — UltraBERT submission scored below champion

**Observation:** Official code submission 59701815, `fad1928/llmprint-v7-ultrabert-neural` v1, scored 0.393. V6 remains at 0.419. Kaggle reported one submission remaining today after this result.

**Decision:** Do not promote or blend UltraBERT based on its provisional 0.897 calculated grouped score. The gap between local calculation and public score strengthens the need to resolve checkpoint fold provenance. Keep the checkpoint matrix diagnostic queued.
