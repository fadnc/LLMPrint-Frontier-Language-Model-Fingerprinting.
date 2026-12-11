# Public two-stage Qwen3 LoRA review

## Source and claimed results

The public notebook is [Nishant Dahal's Two-stage LoRA on the public pool](https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool). It reports public balanced accuracy 0.592 and local grouped CV 0.593 for a blend of a four-view n-gram SVC, Qwen3-8B and Qwen3-14B LoRA readers, a centered-twin correction and Sinkhorn balancing. The checkpoint dataset card reports 0.569 local CV for each single LoRA. These are source-author claims, not yet reproduced by LLMPrint.

The source kernel attaches `nishantdahal/ntl-two-stage-lora` and version 1 of official Kaggle model sources `qwen-lm/qwen-3/Transformers/8b-base/1` and `.../14b-base/1`. The source says it takes 34,940 external passages for one epoch, then all 2,699 official training passages for two epochs. Therefore the published full-data checkpoints do not provide unbiased official-row OOF predictions. This is an evaluation-provenance limitation, not by itself a competition-inference prohibition.

## Architecture

1. Fit a four-view sparse TF-IDF LinearSVC on official train plus the attached public pool.
2. For each Qwen checkpoint, use early/middle hidden states from the first 24 (8B) or 27 (14B) layers, merged LoRA weights, and the source's plain head.
3. Add a centered-twin head to topic clusters in the current test batch.
4. Sum fixed weighted log probabilities and apply the source's batch balancing when the test input has at least 50 rows.

This design combines independent text classification with transductive batch logic. It must be evaluated as the source's complete pipeline and not merged with independent-inference candidates without separate robustness evidence.

## Eligibility and caveats

- The dataset declares CC BY-SA 4.0 and lists the 14 constituent public datasets and attribution. Some constituent sources are described as proxy generations; exact served-model provenance is not independently established for every row. We preserve the publisher's claims and do not relabel the pool as Tier A.
- Qwen3-8B-Base and Qwen3-14B-Base are Apache-2.0 on their official model cards: [8B](https://huggingface.co/Qwen/Qwen3-8B-Base), [14B](https://huggingface.co/Qwen/Qwen3-14B-Base).
- The competition rules allow freely and publicly available external data, including pretrained models, with internet disabled and a nine-hour GPU notebook cap: [official competition description](https://www.kaggle.com/competitions/name-that-llm/overview/description).
- One Qwen3-14B early-layer stack is estimated to require sharding across two T4 GPUs. The public kernel metadata declares `NvidiaTeslaT4`; this V7 run logs the actual GPU count and uses the 8B+SVC reduced path if the runtime supplies fewer than two devices.
- Class balancing and centered twins depend on the test batch composition. They are reproduced as a separately labeled public-reference candidate; no claim of batch robustness is made.

## Reproduction status

The public notebook was inspected cell by cell. V7's candidate notebook keeps the source architecture and fixed blend settings while replacing recursive path discovery with explicit Kaggle dataset/model mounts, recording checksums, validating model configs and reading the hidden test input dynamically. Its Kaggle run/submission status is tracked in `reports/v7/experiment_registry.csv`.
