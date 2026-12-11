# V5 baseline reproduction and frozen V6 confirmation

V5's pinned release and exact class order were verified before the V6 experiments. All nine V6 canonical Parquet checksums match the acquisition manifest. The locked external set had zero normalized-text or prompt-overlap matches with the prior archived V5 source-evaluation cohorts.

## V5 archived environments

| Environment | Balanced accuracy | Macro F1 | Provider accuracy |
|---|---:|---:|---:|
| original | 0.4297 | 0.4224 | 0.7532 |
| topic | 0.3956 | 0.3884 | 0.7455 |
| 103 | 0.4230 | 0.4148 | 0.7506 |
| 271 | 0.4263 | 0.4178 | 0.7536 |

The historical Kaggle V5 public score remains 0.409; this is a deployment score, not a fresh research holdout.

## Frozen external confirmation (five-class Claude conditional task)

The frozen V6 Claude+Google candidate scored 0.5500 BA and 0.5391 macro F1 on 300 Tier B Claude rows, compared with 0.4867 BA for the V5 Claude specialist. The paired prompt-bootstrap interval for the BA difference is [0.0200, 0.1067]. The cohort covers five Claude classes and 60 prompt ancestries; it is not an 18-class competition metric.

This one-time cohort is separate from the prior archived cohorts by exact normalized text and prompt comparisons. It is external evidence, but it remains conditional on the audited source labels and is not a Kaggle hidden-test score.
