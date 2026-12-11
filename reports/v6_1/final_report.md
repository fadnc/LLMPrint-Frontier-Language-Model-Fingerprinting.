# V6.1 likelihood deployment resolution — interim final report

## Decision

Keep V5 as production champion (Kaggle public balanced accuracy 0.409). The frozen V6 Claude+Google specialist is promising and has been packaged separately without PB115, but its Kaggle diagnostic is still running; no competition promotion or score is claimed. PB115 fusion is not promoted because full nested V5 refitting is unavailable and the existing cached-probability blends are exploratory.

## Findings

1. The frozen Claude+Google candidate is exactly recoverable and checksum verified. It improves original grouped full-class BA by 1.78 pp, topic-held-out BA by 2.12 pp, and grouped seed 103/271 BA by 1.30/2.26 pp against V5. Prompt-group paired intervals are positive in these reused official-corpus evaluations. Calibration ECE worsens by 1.29 pp. Its one-time locked five-class Claude conditional BA was 55.00% vs 48.67% V5; this is not full 18-class accuracy. It has no PB115 dependency.
2. PB115 rows align exactly to all 2,699 official IDs. Its 61 ordered features are finite; fold-local StandardScaler and balanced logistic regression reproduce conditional GLM-pair BA at 94.67% original, 94.00% topic, 94.33% seed 103, and 94.33% seed 271. Kaggle diagnostic reproduced 95.00% on its five grouped folds. Its full 18-class score in that diagnostic (21.79%) is a conditional specialist input result, not a standalone competitor.
3. Feature-set grouped conditional results (original / topic / seed103 / seed271): Flash 24 = 74.33/73.67/72.67/73.33%; GLM-5.3 24 = 70.67/68.00/69.33/68.00%; paired 61 = 94.67/94.00/94.33/94.33%; six simple relative features = 94.00/93.67/93.00/93.33%. The six-value relative subset is close in conditional BA but has not passed nested calibration or raw extraction compatibility tests.
4. Exploratory fixed-strength-1 fusion of paired 61 features with archived V5 OOF probabilities yielded 46.82% original and 43.60% topic full-class BA, but this is not nested: the V5 probabilities are not outer-fold refits. ECE worsened to 16.52% from 13.80% on original grouped predictions. No deployment conclusion can be drawn from this blend.
5. The public notebook embeds exact paired-token feature code. It needs aligned per-token outputs (logp, entropy, logp second moment, rank), with extra per-model and pairwise statistics. PB115 archived feature rows do not identify exact model/tokenizer/runtime revisions. Kaggle mirrored GLM segments total 395,698,438,464 bytes and carry unknown license fields without source manifests. They remain blocked.
6. Official Z.ai Flash BF16 is MIT licensed but is a 320B-total-parameter checkpoint and unsuitable for local extraction. The ggml-org Q2_K_S quantization is about 110 GB but the mirror declares `other`; official base lineage alone does not establish conversion/mirror redistribution rights. No model was downloaded. Alternative quantization sensitivity is therefore blocked.

## Validation and operational status

- Regression tests: 11 passed (`tests/v5`, `tests/v6`). Ruff: both V6.1 scripts pass.
- Exact V6 candidate CUDA runtime recorded at 3, 100, 1k, 4k, 6k rows; 6k inference 220.04 s, plus 24.52 s initialization. Peak process RSS 2.50 GB, VRAM allocated 488 MB/reserved 568 MB. CPU/GPU parity measured only at 3 rows; no full CPU scalability claim.
- Private Kaggle diagnostic notebook version 1 completed under `fad1928/llmprint-v6-multilayer-claude-diagnostic`, CPU and internet disabled. It processed 100 rows in 65.12 seconds end-to-end; all logged stages were `ok`, and the downloaded Parquet had 100 unique IDs, no nulls, exactly `id, model`, and only the 18 official labels.
- The separate production notebook version 1, `fad1928/llmprint-v6-multilayer-claude-cpu`, also completed offline. Kaggle's ordinary notebook preview mounted only three example test rows, not the hidden scoring batch. It wrote and read back a valid 3-row Parquet in 38.17 seconds measured stages, with peak process RSS 1.81 GB. This does **not** verify hidden-test scale or competition runtime.
- The V6 notebook was submitted through Kaggle's supported code-competition mechanism after checking current submission limits (3 available immediately before submit; 2 prior submissions today). V6 submission ID `59699955` is now PENDING. This is the first public score attempt for this V6 candidate; there is no score yet. The hidden-scoring execution will be the first full hidden-batch runtime/schema check. The other submission `59699382` is also still PENDING.

## Required blocker: nested validation

The requested nested full-stack fusion cannot be honestly computed from cached V5 OOF probabilities. There is no available complete V5 trainer/refitter implementing outer-fold exclusion for every lexical, embedding, calibration, and stack component. A proper run needs outer refits plus inner cross-fitting, with external prompt ancestry exclusion. `nested_fusion_results.csv` records this as BLOCKED. The existing four-environment PB115 conditional evaluation remains valid for the conditional specialist only.

## Artifact lineage and legal status

`glm_artifact_provenance.csv`, `quantization_candidates.csv`, and `feature_lineage.md` record source evidence and unresolved terms. Public competition instructions allow freely/publicly available external data and pretrained models, require internet off, and set a nine-hour CPU/GPU runtime cap. That competition rule does not resolve upstream model/data license questions. Anthropic's current help article permits classifier/content-categorization training with Claude outputs, subject to its stated limits; this does not retroactively resolve the licenses or provenance of these separate corpora. Generative proxy training remains on hold.

## Next action

Wait for the already-running private diagnostic to finish and verify the retrieved 100-row outputs and artifact hashes. If it passes, the V6 Claude+Google specialist may be considered for one competition submission after checking pending submission status/quota; V5 remains the fallback. Do not submit PB115 until a true nested V5 refit is implemented and eligible raw GLM inference weights are pinned.

