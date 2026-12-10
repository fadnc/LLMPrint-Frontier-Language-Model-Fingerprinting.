# V4 research journal

## Checkpoint 1

Started on `research/v4-distribution-robust` from the verified V3.1a deployment branch. Preserved the production B release and all historical submissions. Recorded the selection rule and distribution-shift hypotheses before running the first V4 experiments.

The workstation reports Windows 11, an Intel i5-12450H with 8 cores and 12 logical processors, 15.7 GiB visible RAM, and an RTX 3050 Laptop GPU with 4 GiB VRAM. Only about 0.34 GiB RAM was free at the first check. Start with cached probabilities and small sparse batches.

The champion's pinned CPU example agreed exactly with Kaggle's archived output. Historical fold replay initially exposed a V3 solver discrepancy under two BLAS threads. Restoring the original four-thread setting matched the stored probability arrays and enabled all six historical replay comparisons. Prompt incompleteness materially reduced the gains of both rerankers. Singleton inference sharply degraded V3 and V3.1a, while B and C were unchanged.

The original feature trial caught a generic probability helper calling len() on a sparse POS matrix. The V4 runner now aligns sparse classifier columns explicitly. The failed attempt was excluded from the final comparison.

## Checkpoints 2-4

Completed the literature survey and built independent lexical/stylometric, discourse, POS and statistical feature probes. Pinned the public MIT NLTK tagger. Re-downloaded the community corpus metadata and canonical CSV, with a byte match. Source holdout and adaptation were run on the screened Claude source, preserving whole prompt ancestries.

DistilGPT2 and LUAR-MUD ran locally on the RTX 3050 using pinned Safetensors. The initial LUAR attempt exposed a missing einops dependency. Installed version 0.8.1 into an ignored artifact directory and reran successfully. DistilGPT2 had completed successfully within the initial combined command. The nested calibration experiment rejected the default lexicographic log-loss class ordering and reran with the explicit taxonomy. Its stack reached the solver iteration cap in some folds.

The full B recipe was freshly refitted for each of five held topic clusters. The exploratory fixed LUAR/Claude average was positive across all measured original-fold stress environments and improved held-topic BA by 1.81 points (paired interval +0.67 to +2.96). The local evidence qualified one independent V4 candidate for deployment checks. It does not establish a public-score gain.

Reviewed the pinned LUAR module and reproduced its single-document episode computation with the backbone, masked mean pooling and saved projection. The standalone path matched all eight selected GPU vectors bitwise without executing the remote model module in production. Only model weights, official model heads and fitted screened specialist artifacts are needed to score.

## Checkpoint 5

The private V4 artifact dataset passed remote byte verification. Kaggle completed the CPU diagnostic on 100 passages in 55.67 seconds and the production example run on version 1. Submitted the pinned CPU notebook once as entry `59639863`. Kaggle completed hidden-test scoring at 0.401. This was 0.003 above B and exhausted the day's submission allowance. Promoted V4 in the deployment registry and retained B as the pinned baseline and rollback release.
