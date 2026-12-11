# V7 initial execution report

## Verified baseline

Kaggle submissions confirm V6 submission `59699955`, notebook `fad1928/llmprint-v6-multilayer-claude-cpu` version 1, completed at public balanced accuracy **0.419**. V5 submission `59683300` scored **0.409**. V6 release payload manifest SHA-256 is `ca1acec3bdae61a059bc259ae20e1ecd20480135a790e05ecdea61b4f78a76a9`. V6 remains champion.

## First large reader: UltraBERT-380M

The private Kaggle diagnostic and separate production notebook both completed offline on a Tesla T4. The model dataset was attached directly; no checkpoints were downloaded to the workstation. The production candidate sequentially loaded all five 18-class fold checkpoints, logged their SHA-256 checksums, predicted the dynamic test CSV, and wrote/read back exactly `id, model`. The visible preview had three rows, so its prediction runtime is not a full hidden-scale benchmark.

Production preview stage time was 6.67 seconds total model loading and 1.72 seconds prediction across five folds; peak process RSS was 1.48 GB and peak reserved GPU memory 0.74 GiB. The separate diagnostic's peak RSS was 1.55 GB and peak reserved GPU memory 1.42 GiB. Actual Kaggle GPU is Tesla T4, Python 3.13.16, PyTorch 2.11.0+cu130 and scikit-learn 1.6.1.

### OOF discrepancy

The diagnostic reconstructed the public training notebook's `GroupKFold(5)` on all 2,699 official training rows. It verified 150 prompt groups, 30 held-out groups per fold, zero prompt overlap, exact local/Kaggle training ID order, all 18 classes and exact config class order. The resulting prediction score was 0.89699 balanced accuracy and 0.89666 macro F1.

That result is not valid OOF evidence. A second Kaggle run scored every checkpoint against every reconstructed held-out fold. All 25 checkpoint/fold balanced accuracies ranged from 0.724 to 0.976; none of the five checkpoints shows the expected low performance on a fold it excluded. The public training notebook's fold-0 example and the uploaded checkpoint set therefore do not establish the uploaded weights' held-fold exclusions. The exact training lineage is unknown, but validation-row exposure is strongly indicated. See `ultrabert_fold_lineage_matrix.csv`. The 0.897 number is retained only as a forensic finding and was not used for selection.

The 0.393 public score confirms poor transfer to the hidden distribution despite the high reconstructed train score. UltraBERT is rejected for promotion and not blended.

## Kaggle candidate

The clean production notebook `fad1928/llmprint-v7-ultrabert-neural` version 1 completed its ordinary private GPU execution. Code submission **59701815** completed with public score **0.393**, 0.026 below V6. UltraBERT is not promoted. Kaggle reported one submission remaining today after this result.

The competition overview permits freely and publicly available external data, including pretrained models, with internet disabled during notebook execution; the notebook meets those conditions. The dataset and base model declare Apache-2.0. See the linked rule and model sources in `research/v7/public_model_review.md`.

## Decisions and next work

- Keep V6 at 0.419 as champion; UltraBERT scored 0.393.
- Keep the UltraBERT lineage anomaly documented; exclude its calculated 0.897 from model selection.
- Lineage investigation completed: all checkpoint/fold combinations score 0.724–0.976, indicating the public fold filenames do not provide held-out predictions for the reconstructed split.
- Do not blend UltraBERT with V6 until OOF lineage is resolved or independent evaluation is available.
- Continue artifact audits for smaller eligible readers. GLM likelihood weights remain blocked by unresolved mirror provenance and licensing.
- This checkpoint demonstrates a functioning large-reader Kaggle GPU inference path, not a full-scale hidden-input runtime validation.

## Higher-potential public reproduction in progress

Nishant Dahal's public two-stage Qwen3 LoRA notebook reports 0.592 public and 0.593 grouped CV for its full 8B+14B+n-gram blend. These remain author-reported. The attached dataset declares CC BY-SA 4.0; official Qwen3 base model sources are attached at version 1. The released LoRAs were trained on all official rows, so their reported local CV is not valid OOF evidence for these released checkpoints. Kaggle notebook version 4 failed before neural scoring with a missing `scipy.special.softmax` import. Version 5 fixed the import and completed offline inference on two Tesla T4 GPUs. It loaded both the 8B and 14B Qwen3 readers, processed the 3 visible test rows, and wrote/read back a valid `id, model` Parquet with exact ID order and official labels. Total runtime was 295.64 seconds. Logs report cumulative milestones at 204 seconds (n-gram), 251 seconds (after 8B), and 296 seconds (after 14B/completion); these are not isolated model-load or prediction timings, and peak RAM/VRAM was not recorded. The production preview is not full-scale runtime evidence. A private 100-passage label-free scalability diagnostic is queued; no competition submission has been made for this candidate.


## Qwen3 scale rehearsal and submission

The private Kaggle scalability notebook processed 100, 1,000, and 4,000 label-free passages with unique synthetic IDs. These are runtime and schema checks only; no accuracy was computed. The 4,000-row run completed in 1,329.59 seconds on 2x Tesla T4, with peak host RSS 22.69 GB. The 8B stage took 369.76 seconds and reserved 15.41 GB of 15.64 GB on one T4. The sharded 14B stage took 696.03 seconds and reserved 12.96 GB and 9.62 GB on the two T4s. The output had exactly 4,000 unique synthetic IDs, `id, model` columns, and no missing predictions. The 8B memory headroom is narrow, but the measured target-scale run completed.

Competition submission **59707527** was accepted from `fad1928/llmprint-v7-two-stage-qwen3-lora` version 5. It is pending hidden-test execution and scoring. V6 remains champion at 0.419 until a higher score is returned.
