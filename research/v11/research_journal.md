# V11 research journal

## 2026-12-14 — Gemini specialist completion

- Verified the audited V6 admitted Parquet against its SHA-256 manifest and confirmed the cached official/external embedding fingerprints match current row order.
- Confirmed 381 admitted Gemini records from the direct Google route in `prvsiyan/prvsiyans-extended-name-that-llm-dataset`: 128 Gemini 3.1 Pro Preview, 127 Gemini 3.6 Flash, 126 Gemini 3.8 Flash, zero Gemini 3.7 Flash. There are 378 ancestry groups; three prompt panels contain two distinct Gemini labels. There are no duplicate ancestry/class pairs.
- Ran fold-local official-only 4-way, official-only/external-only/equal-class-source-pooled 3-way, and 3.6/3.8 pair specialists with frozen LUSR layer 6 and layer 6+12 representations across original grouped folds, topic holdout, and grouped seeds 103/271.
- The three-way official layer-6 head achieved conditional BA 0.649 on original folds; fixed 0.30 mass-preserving correction changed full V5 OOF BA by +0.0026 (paired prompt CI -0.0037 to +0.0089). Seed 103: +0.0041 (CI -0.0022 to +0.0104); seed 271: +0.0011 (CI -0.0044 to +0.0067); topic: +0.0007 (CI -0.0056 to +0.0074). This is promising but inconclusive and not V9 validation.
- External-only 3-way conditional BA was 0.511. Pooled equal-class/source BA was 0.627, below official-only. Four-way official BA was 0.480 and did not improve full BA consistently. The 3.6/3.8 official-only pair BA was 0.737, consistent with prior V6 results; its full V5 fusion is also a repeated historical benchmark.
- A first run stopped before fitting because the audit incorrectly treated matched prompt ancestry across different models as duplicate data. A second run exposed tuple-based pandas column indexing. Both were fixed; no metrics from failed runs were used.
- V9-C remains production champion at public BA 0.605. No V11 submission was warranted because V9-C has no valid aligned OOF matrix, and the V5-based specialist gains were small with confidence intervals crossing zero.
