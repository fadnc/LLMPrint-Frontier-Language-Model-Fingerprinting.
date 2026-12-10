# V5 research journal

## Checkpoint 1 work

Branched from the published V4 repository while preserving local user changes. Verified official data and the four release manifests and replayed the archived class order, fold coverage and exact V4 fusion. Initial manifest parsing assumed a common schema. The V4 and Claude heads record per-version model checksums separately, so verification was updated to cover both schemas. The first error export also exposed a NumPy interval serialization mismatch, corrected before freezing the manifest.

Recorded the independent-cohort protocol, promotion gates and hypotheses before trial models. Downloaded and audited the new Kaggle source. The first ancestry scan failed because the screened training Parquet intentionally omits prompt text. Reused its verified raw source for the prompt comparison and kept the screened file for response overlap. Freeze contains only direct Anthropic rows and is five-class conditional. Fresh full refits launched on grouped seeds 103 and 271 and on an alternate content partition.

## Neural feasibility and fine-grained attribution

The initial DistilRoBERTa sanity experiment exposed three early nonfinite gradient norms under the default AMP scaler. Lowering the initial scale to 1024 yielded zero skipped updates and memorized 18 samples in six epochs. Frozen head, rank-8 adapter and last-layer unfreezing reached 20.19%, 27.04% and 29.81% on outer fold 0. Restoring the best inner checkpoint was essential because loss and balanced accuracy did not always move together. Used only local standard Transformers model classes.

The same LUSR adapter ran a paired-sampler comparison with CE, auxiliary provider, contrastive, and both losses. All underperformed the plain-sampler adapted head on exact-model pilot BA. Discarding prompt information did not prove attribution improved. The cached-vector pair correction recovered eight net exact decisions on official folds and nine on the alternate topic partition. Both paired intervals cross zero.

The first execution of the paired suite encountered a transient configuration revision key mismatch while the settings moved between YAML files. The plain pilot was retained and the paired factorial was restarted successfully with the new settings. Frozen DistilRoBERTa MLP fits reached the configured convergence limit.

## Candidate qualification

The pooled head beat V4 on all four full-corpus comparisons. The worst point-estimate change across the four environments and their length strata was -0.27 points. The frozen Claude cohort check rose from 44.33% to 50.67% conditional BA on the same GPU. This local evidence passed the predeclared research gates. Packaged a 211,900-byte head in a separate versioned artifact dataset and benchmarked the full path through 6,000 passages. The notebook output retained all example labels under CPU/GPU comparison and changed at most 2.10e-7 under singleton and reorder tests. Kaggle completed the 100-row private CPU diagnostic.

Kaggle completed both private CPU notebooks. The 100-row diagnostic took 64.21 seconds. The production CPU example matched all three local GPU labels and IDs. The official CLI returned zero remaining slots after completion. Saved the exact candidate pins for the next available submission. V4 remains champion at 0.401.
