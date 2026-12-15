# V13 checkpoint

V9-B removes ATLAS from V9-C while retaining V7, ModernBERT, and DeBERTa. Its 4,000-row offline runtime rehearsal completed in 1,589.65 seconds on two Tesla T4 GPUs. Peak process RAM was 4.03 GiB. Peak allocated VRAM was 3.46 GiB and 8.71 GiB across the two devices. The generated Parquet had 4,000 unique IDs and the expected `id, model` schema with all 18 labels. Inputs were cyclic samples of official training text, so no accuracy was measured.

V9-B was submitted as Kaggle submission 59913498 using notebook `fad1928/llmprint-v9b-v7-encoders`, version 1. Kaggle reports status PENDING. The public score has not returned. V9-C remains the verified champion at 0.605 (submission 59795450).
