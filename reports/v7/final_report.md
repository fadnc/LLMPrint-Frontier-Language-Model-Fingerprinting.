# V7 initial execution report

## Verified baseline

Kaggle submissions confirm V6 submission `59699955`, notebook `fad1928/llmprint-v6-multilayer-claude-cpu` version 1, completed at public balanced accuracy **0.419**. V5 submission `59683300` scored **0.409**. V6 release payload manifest SHA-256 is `ca1acec3bdae61a059bc259ae20e1ecd20480135a790e05ecdea61b4f78a76a9`. V6 remains champion.

## First large reader: UltraBERT-380M

The private Kaggle diagnostic and separate production notebook both completed offline on a Tesla T4. The model dataset was attached directly; no checkpoints were downloaded to the workstation. The production candidate sequentially loaded all five 18-class fold checkpoints, logged their SHA-256 checksums, predicted the dynamic test CSV, and wrote/read back exactly `id, model`. The visible preview had three rows, so its prediction runtime is not a full hidden-scale benchmark.

Production preview stage time was 6.67 seconds total model loading and 1.72 seconds prediction across five folds; peak process RSS was 1.48 GB and peak reserved GPU memory 0.74 GiB. The separate diagnostic's peak RSS was 1.55 GB and peak reserved GPU memory 1.42 GiB. Actual Kaggle GPU is Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130 and scikit-learn 1.6.1.

### OOF discrepancy

The diagnostic reconstructed the public training notebook's `GroupKFold(5)` on all 2,699 official training rows. It verified 150 prompt groups, 30 held-out groups per fold, zero prompt overlap, exact local/Kaggle training ID order, all 18 classes and exact config class order. The resulting prediction score was 0.89699 balanced accuracy and 0.89666 macro F1.

That result is not accepted as valid OOF evidence. It is sharply inconsistent with the publisher's stated OOF balanced accuracy of 0.408 and fold scores around 0.36–0.45. The dataset card also mentions external training data, while the inspected public training notebook reads official `train.csv`. Checkpoint training exclusions, source revisions and artifact lineage are therefore unresolved. The calculated 0.897 is reported as a forensic anomaly, not as a qualified validation score; no fusion selection used it.

A follow-up private GPU diagnostic is queued to score each of the five checkpoints against all five reconstructed validation folds. This will test whether the uploaded fold directories are permuted or appear to include rows assigned to their purported holdout.

The 0.393 public result is a direct warning against interpreting the provisional 0.897 local calculation as generalization. The latter remains invalid for model selection until checkpoint fold exclusions are reconciled.

## Kaggle candidate

The clean production notebook `fad1928/llmprint-v7-ultrabert-neural` version 1 completed its ordinary private GPU execution. Code submission **59701815** completed with public score **0.393**, 0.026 below V6. UltraBERT is not promoted. Kaggle reported one submission remaining today after this result.

The competition overview permits freely and publicly available external data, including pretrained models, with internet disabled during notebook execution; the notebook meets those conditions. The dataset and base model declare Apache-2.0. See the linked rule and model sources in `research/v7/public_model_review.md`.

## Decisions and next work

- Keep V6 at 0.419 as champion; UltraBERT scored 0.393.
- Investigate the checkpoint/OOF discrepancy by comparing public checkpoint fold lineage and, if needed, evaluating each checkpoint against every reconstructed fold. Do not use the 0.897 as a promotion signal.
- Do not blend UltraBERT with V6 until OOF lineage is resolved or independent evaluation is available.
- Continue artifact audits for smaller eligible readers. GLM likelihood weights remain blocked by unresolved mirror provenance and licensing.
- This checkpoint demonstrates a functioning large-reader Kaggle GPU inference path, not a full-scale hidden-input runtime validation.
