# V6 public pipeline reproduction checkpoint

## Reference notebook audit

The supplied notebook SHA-256 is `5459295c87b43b8d4b11e586bb08b70e7c1e5d112c2608ddece410ac43d02e1e`. It contains 64 cells, 18 `%%writefile` Python modules, and a five-entry compressed payload. The author's public score claims range from 0.729 to 0.730 in different notebook sections; neither has been reproduced. The visible three-row run follows `FAST_COMMIT`, which skips the production readers and GLM likelihood path. Extracted modules and payloads were inspected but not executed. See the forensic audit and source hashes for details.

The described full pipeline combines an ensemble of neural readers, batch-dependent Sinkhorn adjustment, selective GLM-5.3/Flash token likelihood, and sibling/typographic decisions. Dynamic recursive artifact discovery and conflicting source declarations prevent a faithful end-to-end run until the exact active artifact set is pinned.

## Dependency and eligibility findings

Kaggle metadata currently exposes all 27 declared dataset dependencies. Their listed files total 427.11 GB, including 395.70 GB across three GLM segment datasets whose license fields are `unknown`. Eleven dependencies declare `unknown` or `other` licenses. Public reader artifacts generally lack verified training provenance and fold-specific exclusion manifests, so their predictions cannot be treated as OOF. Reader benchmark rows therefore remain blocked, rather than being scored as zero. See `dataset_metadata_audit.csv` and `artifact_eligibility.csv`.

## PB115 feature experiment

The public PB115 dataset declares CC0-1.0 and contains 2,699 rows aligned exactly by ID and order with the official training CSV. Its paired table has 61 numeric features. The upstream GLM revisions and feature-generation lineage remain unverified; this confirms metadata, schema, and alignment, not the authorship or exact model revisions behind every value.

Fold-local standardized logistic regression reached 94.67% conditional balanced accuracy for distinguishing the two GLM labels on archived grouped folds. The same experiment reached 94.00% on the topic-held-out split and 94.33% on each of grouped seeds 103 and 271. This is conditional sibling discrimination, not full 18-class accuracy.

An exploratory, mass-preserving fusion with V5 OOF probabilities reached 46.82% BA on original folds, 43.60% topic-held-out, 46.04% seed 103, and 46.34% seed 271 at full specialist strength. The mix grid was evaluated on reused internal environments; it is not a confirmatory blend choice. The full-strength update also worsened ECE from 13.80% to 16.52%. Nested cross-fitting and a validated raw-feature inference path are still required before deployment.

## Kaggle diagnostic

Private CPU notebook version 2 completed with internet disabled. It performed five-fold grouped evaluation on all 2,699 training passages, covering 150 prompt groups with zero group overlap. Kaggle measured 21.79% full-18-class BA and 95.00% conditional GLM-pair BA on a separate seed-571 partition. Local archived-fold measurements were 21.53% and 94.67%, respectively. The output contained 2,699 unique IDs with exact coverage and valid classes. Notebook URL: https://www.kaggle.com/code/fad1928/llmprint-v6-pb115-likelihood-diagnostic. This was a diagnostic notebook, not a competition submission, and it produced no public score.

## Unresolved work and deployment status

The large GLM segment artifacts, raw extraction implementation, licenses, and exact source checkpoints are not sufficiently verified for use. Public reader training exclusions are also unavailable. The full public reference reproduction and reader ablations remain blocked. No reference production notebook was submitted. V5 remains the public champion at 0.409; the reference notebook's 0.729–0.730 claim remains author-reported only.
