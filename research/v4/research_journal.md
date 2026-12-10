# V4 research journal

## Checkpoint 1

Started on `research/v4-distribution-robust` from the verified V3.1a deployment branch. Preserved the production B release and all historical submissions. Recorded the selection rule and distribution-shift hypotheses before running the first V4 experiments.

The workstation reports Windows 11, an Intel i5-12450H with 8 cores and 12 logical processors, 15.7 GiB visible RAM, and an RTX 3050 Laptop GPU with 4 GiB VRAM. Only about 0.34 GiB RAM was free at the first check. Start with cached probabilities and small sparse batches.

The champion's pinned CPU example agreed exactly with Kaggle's archived output. Historical fold replay initially exposed a V3 solver discrepancy under two BLAS threads. Restoring the original four-thread setting matched the stored probability arrays and enabled all six historical replay comparisons. Prompt incompleteness materially reduced the gains of both rerankers. Singleton inference sharply degraded V3 and V3.1a, while B and C were unchanged.

The original feature trial caught a generic probability helper calling len() on a sparse POS matrix. The V4 runner now aligns sparse classifier columns explicitly. The failed attempt was excluded from the final comparison.
