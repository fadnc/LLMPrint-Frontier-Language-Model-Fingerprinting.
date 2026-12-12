# Public OOF reader audit

## Scope and source files

This audit independently checked two public prediction packages against the official 2,699-row training file. The official CSV SHA-256 is `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`. Both archives contain the canonical 18-class order. Results below are local replays of released predictions; they are not Kaggle submission scores.

### Utkarsh Qwen3-8B two-stage LoRA

Dataset: [`utkarshkviim/ntl-lora-v3-qwen3-artifacts`](https://www.kaggle.com/datasets/utkarshkviim/ntl-lora-v3-qwen3-artifacts). The declared fold vector assigns each prompt group to one fold, the per-fold validation indices match `folds.npy`, and the five fold logits exactly reassemble the full OOF array. Fold sizes are 540, 540, 540, 539, 540. The artifact reports 5-fold prompt-grouped validation.

- Replayed BA: **0.5594**; macro F1: **0.5545**; log loss: **1.2483**.
- OOF logits SHA-256: `8e81fff3321c7043dc815430cf231072a81f7c0e9069619f09f0648ab2b86252`.
- The dataset declares Apache-2.0. Its source description says stage one used an external Open Pool and stage two used official data. The external corpus rights/provenance still require a separate review before inference use.
- No V7 OOF probabilities exist, so complementarity to V7 is unknown. The result alone does not qualify this reader.

The package reports 0.5849 for LoRA plus 0.4 TF-IDF and 0.5883 after Sinkhorn. Those are the publisher's grouped-CV figures, not reproduced here as a submission score; they are not used for V8 model selection.

### Lightning nested Qwen/encoder OOF component

The audited component is `ntl-oof-q35-heads` from [`lightningv08/ntl-olmo2-native24-final-inference-assets`](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets). Its component metadata declares Apache-2.0, while the aggregate dataset has a mixed/Other license category. The exact official train hash, row IDs/order, class order, OOF archive hash, five outer prompt-group folds, and three inner folds per outer fold were verified. Every row appears in outer validation once; outer prompts do not overlap; inner validation excludes each outer validation fold.

| OOF configuration | Batch context | BA | Macro F1 | Log loss |
|---|---:|---:|---:|---:|
| nested | 1 | 0.4752 | 0.4648 | 1.5922 |
| nested | 3 | 0.5412 | 0.5343 | 1.4269 |
| nested | 6 | 0.5716 | 0.5642 | 1.3281 |
| nested_calibrated | 1 | 0.4801 | 0.4688 | 1.5921 |
| nested_calibrated | 3 | 0.5438 | 0.5361 | 1.4270 |
| nested_calibrated | 6 | 0.5749 | 0.5668 | 1.3284 |
| reference | 1 | 0.4686 | 0.4581 | 1.6150 |
| reference | 3 | 0.5431 | 0.5361 | 1.4518 |
| reference | 6 | 0.5627 | 0.5550 | 1.3607 |

Context values 1, 3, and 6 are part of the published batch-aware inference design. They should not be interpreted as independent single-passage behavior; batch composition is a deployment dependency. The best final weight-selection result of 0.5812 at context 6 is publisher-reported and is not included as a fresh estimate. The dataset's public score claim of 0.516 is also publisher-reported, not an LLMPrint submission.

## Interpretation

These archives add stronger and better documented OOF evidence for public readers than the previously audited L24 array. Utkarsh's per-fold index/logit reconstruction is internally consistent. Lightning's nested split plan is verifiable and its outputs replay to the publisher's nested scores. Neither can yet establish a safe ensemble gain over V7: V7 has no row-aligned official OOF probabilities, and external training-data rights for the Utkarsh pool are not cleared. Lightning's context-dependent outputs also require separate batch robustness and competition-compliance evaluation. Therefore **no candidate is promoted or submitted**. V7 (public BA 0.586, submission 59707527) remains champion.

## Reproduction

Run `python scripts/v8/audit_public_oof_readers.py --train-csv <official-train.csv> --utkarsh-dir research/v8/references/utkarsh_oof --lightning-dir research/v8/references/lightning_oof/name-that-llm-artifacts/ntl-oof-q35-heads --output reports/v8/public_oof_reader_audit.json`. Raw third-party arrays remain local/untracked; retrieve them from the linked Kaggle datasets as needed.
