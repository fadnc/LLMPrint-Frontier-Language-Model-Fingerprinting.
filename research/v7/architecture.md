# V7 architecture

## First reader candidate: public UltraBERT-380M

The initial Kaggle-native candidate is the five-fold prompt-grouped `dmis-lab/UltraBERT-380M` sequence classifier published by `pjmathematician`. It is a 24-layer, 1024-hidden-size encoder with an 18-way CLS classification head. Each fold model was trained by the publisher using `GroupKFold(5)` grouped by `prompt_id`; the public training notebook reads the official `train.csv`. Inference averages the five fold checkpoints.

V7 diagnostic code is in `kaggle/v7_reader/debug_v7_reader.ipynb`. It checks the released class order, reconstructs the publisher split, evaluates each corresponding fold only on its held-out prompts, and averages all five checkpoints for the current dynamic `test.csv`. Models load sequentially, so peak weight residency is one model.

This is the first component, not the final ensemble. Any blend with the 0.419 LLMPrint champion must wait for aligned, valid OOF predictions and leakage review.

## Public reference distinction

The queue-ramp reference is preserved under `references/ntl_queue_ramp/` and its author-reported score is not a verified LLMPrint result. This V7 reader is independently executed from a separately attributed public artifact.
