# LLMPrint V6 public-pipeline, hybrid and generative research status

## Verified baseline and candidate state

V5 remains the pinned production champion at public balanced accuracy **0.409**. Its archived V5 grouped results were reproduced: original 42.97% BA / 42.24% macro F1; topic-held-out 39.56%; seed 103 42.30%; seed 271 42.63%. The V5 manifest, all nine V6 canonical data checksums, class ordering and OOF ID alignment were checked. V6 training previously reused 4,435 of 5,000 V5 external training passages; the V6 Claude pool is not 21,005 entirely novel examples.

A V6 Claude+Google candidate was frozen before the one-time external confirmation. It scored 55.00% conditional BA on the 300-row five-class Claude set, versus 48.67% for the V5 Claude specialist; the paired prompt-bootstrap interval was +2.0 to +10.67 points across 60 ancestries. This is not an 18-class metric or Kaggle result. The archived lockbox lineage audit found no exact normalized-text or prompt match with prior V5 source-evaluation cohorts. The labels have now been opened for that final comparison and are not available for further tuning.

## Public notebook forensic audit

`ntl-0730-queue-ramp.ipynb` is 64 cells, SHA-256 `5459295c87b43b8d4b11e586bb08b70e7c1e5d112c2608ddece410ac43d02e1e`. Eighteen `%%writefile` modules were extracted with per-file checksums. The compressed embedded payload was inspected in isolation; its five files had safe relative paths and were parsed without execution. The notebook's public-score claim is inconsistent: the abstract says 0.729 and its credited parent section says 0.730. Both remain author claims; neither has been reproduced.

The active scoring path is not the described three-reader summary. It includes many fine-tuned readers, Sinkhorn batch calibration, selective GLM likelihood scoring, a PB115 head and decision masks. In interactive mode, `FAST_COMMIT` writes placeholders and later substitutes a character n-gram preview model; it bypasses the large readers and likelihood stage. Therefore the attached 3-row notebook output does not validate full inference.

Kaggle metadata confirms all 27 declared dataset sources are currently public. Their declared files total **427.11 GB**. Eleven sources declare `unknown` or `other` licenses, and adapter training provenance/fold exclusions are unverified. The three GLM segment datasets alone total **395.70 GB**; their Kaggle license fields are `unknown`. Z.ai's official GLM-5.3 license and the Flash MIT model card were reviewed, but the Kaggle segment mirrors have no source checksums or included license evidence. The 10 declared source notebooks and nine model instances are inventoried; their artifacts are not validated as OOF checkpoints. See `reports/v6/reproduction/artifact_eligibility.csv` and `dataset_metadata_audit.csv`.

The parent pipeline credits mathleteutd v8, with upstream reader/model/data contributions from CHEN Han, Dhruv Tibarewal, Nuri Dudak, Nishant Dahal, `vnton37nguyn`, Lucas Boesen, `crtproduction`, Qwen, Z.ai and llama.cpp/ggml. Extracted material is kept under `references/ntl_queue_ramp/` and is not presented as LLMPrint-authored code.

## PB115 likelihood findings

The `lumibee/ntl-prefixb-full-115` dataset declares CC0-1.0. Its 2,699 feature rows align exactly by ID with official training data; the paired parquet has 61 finite, ordered numerical features. This verifies data alignment, not the complete upstream extraction lineage.

Fold-local, prompt-grouped logistic regression produced 94.67% conditional GLM-pair BA on original folds, 94.00% topic-held-out, and 94.33% on each alternative grouped seed. The complete 18-class classifier on just the 61 likelihood features scored about 21.1–21.8% BA and is not a standalone solution.

With precomputed V5 OOF probabilities, a full-strength GLM-pair correction preserving existing GLM probability mass raised internal BA from 42.97% to 46.82% on original folds, 39.56% to 43.60% topic-held-out, 42.30% to 46.04% seed 103, and 42.63% to 46.34% seed 271. Paired prompt-bootstrap intervals for those gains were +3.15–4.48, +3.22–4.74, +3.03–4.48 and +2.92–4.41 percentage points. These are repeated evaluations on the already-used official corpus, not independent test sets. The correction changed 274 top-1 predictions on original folds, fixing 128 and breaking 24. GLM class recall rose sharply, while several other class recalls fell. ECE worsened from 13.80% to 16.52% at full strength, although log loss and Brier score improved.

This is promising local evidence, not a deployment result. The fusion grid was exploratory, so a blend value must be selected with nested cross-fitting that refits the V5 base model outside every outer fold. The public full-pipeline scorer still needs exact GLM feature reproduction, upstream provenance review, storage/runtime testing and private end-to-end diagnostics.

## Kaggle-native diagnostic

Private notebook [`LLMPrint V6 PB115 Likelihood Diagnostic`](https://www.kaggle.com/code/fad1928/llmprint-v6-pb115-likelihood-diagnostic), version 2, completed on CPU with internet disabled. Version 1 failed because it assumed a flat dataset mount; its actual traceback was retrieved and the owner-qualified mount path fixed. Version 2 processed 2,699 training passages, verified all 150 prompt groups and five fold IDs, and produced zero group overlap. Kaggle recorded 21.79% full 18-class BA and 95.00% conditional GLM-pair BA on its seed-571 grouped split. The local result on separate archived folds was 21.53% and 94.67%, respectively. OOF output IDs have exact coverage and are unique. The diagnostic is private, was not submitted to the competition, and creates no score.

The local production-path scalability rehearsal completed 3, 100, 1,000, 4,000 and 6,000 rows on CUDA. The 6,000-row run took 220.0 seconds after 24.5 seconds initialization; the measured peak process RSS was 2.50 GB and peak CUDA reserved memory was 568 MB. The 4,000-row run took 223.8 seconds, showing the wall times are noisy rather than monotonic. CPU/GPU parity on the same three passages had 3/3 label agreement and maximum probability difference 0.000398; no full-scale CPU run was done. Full values are in `reports/v6/reproduction/runtime_benchmarks.csv`.

Kaggle authentication resolved to `fad1928`. Four competition submissions remained at the last quota check; no V6 competition submission was made. The public reference score and any improvement over V5 remain unverified.

## V6-G and deployment blockers

The Claude generative-proxy experiment was blocked before training. Anthropic's official Help Center says Claude Outputs may not be used to train models that compete with Anthropic's offerings, while the external corpus does not establish a permission exception. See `research/v6/generative_proxy_design.md`.

Public reader benchmarks are not reported because the referenced reader checkpoints lack verified training-fold exclusion manifests and no eligible unused evaluation cohort remains. The 300-row lockbox has already served its single final V6 specialist comparison. Full reader inference was not run. The 427 GB attachment set, 11 ambiguous dataset-license declarations, large unverified adapters, mirror/source disagreement, recursive artifact discovery and dynamic checkpoint loading remain concrete reproduction risks.

No reference production notebook was uploaded or submitted. No new competition score was obtained. V5 remains the deployment champion at 0.409. The immediate next research action is nested, cross-fitted V5-plus-PB115 fusion, followed by exact raw feature extraction only if artifact terms and Kaggle storage/runtime are resolved.
