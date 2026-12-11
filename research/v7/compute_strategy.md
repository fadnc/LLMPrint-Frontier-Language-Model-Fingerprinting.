# V7 compute strategy

The local RTX 3050 is reserved for source inspection, artifact metadata, lightweight data checks and orchestration. Large weights stay attached to Kaggle. V7 diagnostic uses one Kaggle GPU and processes one 380M model at a time. It logs checkpoint load and prediction time, process RSS, GPU allocated/reserved/peak memory, active threads and cleanup between fold models. Internet is disabled.

Before V7, Kaggle reported 25.66 GPU hours remaining out of 30, refreshing 2026-12-12 UTC. This quota value is a dated snapshot and must be refreshed before additional long runs. The diagnostic is launched first to measure real throughput before considering LoRA training or likelihood extraction.
