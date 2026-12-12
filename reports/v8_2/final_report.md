# V8.2 checkpoint report

## Verified production state

The authenticated Kaggle CLI history verifies submission **59707527**, V7 Qwen, status `COMPLETE`, public balanced accuracy **0.586**. V7 remains the production champion. The same history shows the V7 UltraBERT attempt at 0.393 and V6 specialist at 0.419. No V8.2 submission was made.

## Public notebook audit

Eight requested/supplied notebooks were statically parsed, totaling 341 cells; 151 `%%writefile` module instances were extracted with per-notebook and per-module SHA-256 records. No notebook cell or extracted module was executed. The requested `ntl-0730-queue-ramp(1).ipynb` name was absent; the supplied directory had `ntl-0730-queue-ramp.ipynb`, whose hash is in the manifest. The separate root-level notebook was not substituted.

These notebooks share substantial source lineage. The L24 readers, native Q8 reader, GSQ path, PB115 likelihood, sibling-odds decisions and later class-tagged GPT stage are components in a continuing public pipeline, not eight independent models. The reported public 0.725–0.734 values and component metrics remain author-reported. In the supplied lineup notebook, its character n-gram analysis reports saved grouped OOF BA 0.307; the text says the scoring rerun skips that analysis and uses the existing public stack.

The active L24 config contains q14v5, q8v5, ll8v5, n14b_clean, q25_14 and a DeBERTa encoder. Selected depths are 2, 4, 6, 8, 12, 16, 20 and 24 with plain and optionally centered heads; some configurations add Gaussian heads. Native Q8 is a different 36-layer Qwen3-Embedding-8B model with eight selected depths, rank-16 trainable branches on seven projections, five fold states and plain/centered heads. Centered inference depends on inferred groups and must not be conflated with independent passage inference. The GSQ module's implementation expects 64 layers and hidden size 5120, despite notebook display text describing “Qwen3.8-27B”; exact asset identity was not established.

## Execution mode defect

The public notebook's `FAST_COMMIT` path bypasses full model inference. Depending on the notebook, it writes a fixed placeholder label or a small TF-IDF preview. Full readers and GLM scoring are guarded by the opposite path. These cells were not run. A successful preview cannot be treated as neural execution or as evidence for the hidden scoring path.

## Reader and likelihood evidence

### CL5 compact readers

The CL5 bundle provides a 2,699-row OOF archive and fold arrays. The archive aligns with the official train file and canonical class order. For its Llama 3.2 3B reader, five prompt-group folds have sizes 540/540/540/540/539; every prompt is wholly assigned to one fold. Fold `best_ckpt` and `best_bz` metadata show checkpoint selection by balanced accuracy on that fold's own validation data. The selected snapshots reconstruct the published OOF logits to approximately `1e-4`, but the checkpoint-selection process has validation-label feedback. Consequently the replayed CL1 numbers (Llama 3.2 3B 0.5986 BA, with other readers between 0.5538 and 0.5838) are exploratory and optimistic; they are not valid untouched OOF evidence and were not used to select a model.

The CL5 dataset's license is `other`, the source-training pool is not fully established in the reviewed files, and the per-fold checkpoints are `.pt` artifacts loaded by `torch.load`; its loader also uses `trust_remote_code=True`. These checkpoints were not deserialized or run. The separate CL5 base package has model-specific license notes and safetensors, but base licenses do not clear the trained reader or its data.

The CL6 dataset appears in Kaggle search, but `kaggle datasets files` returned HTTP 403, preventing a complete file inventory. Its reader was not run.

### Class-tagged GPT likelihood

The public implementation uses Qwen3-4B-Base with an r16 LoRA, four class prefixes, a 288-token passage cap, and a 54-feature conditional-likelihood summary feeding a four-class logistic head. The source masks prefix and padding positions from passage likelihood scores and checks pinned reference data. The adapter is safetensors (132,175,832 bytes; SHA-256 `5920b178ca9f226a71c684f1d700ac083ee3c161b6f911fa9ff14fa7c9f6e171`). The local package writer metadata declares `other`; the current Kaggle API metadata reports Apache-2.0. This conflict is recorded.

The publisher says its adapter was trained from 34,760 passages across 39 community datasets in 8,690 matched four-way prompt panels, with official competition texts excluded from adapter training. These source records were not verified individually. Because GPT-generated data contributes to training, the applicable provider terms and the scope of the non-distributed classifier exception require a documented eligibility determination. No class-conditioned transformer inference has been run. The public conditional results (head 0.672 BA; combined GPT-family 0.748) and full public 0.733 score remain author-reported.

The independent implementation of the supplied 54-feature head was applied to the eight stored reference feature vectors. Its probabilities exactly matched the stored reference (`max absolute difference = 0`); row-sum error was at most `2.22e-16`. This validates only the post-feature affine head, not model loading, token likelihood extraction, or predictive accuracy.

### LUSR/LoRA24 and Native Q8

Prior V8 audit found the published L24 OOF fold reconstruction label-informed, and adapter-source lineage incomplete. Native Q8 code is readable, but the exact attached asset version, source-use rights and fold training lineage have not been established here. Neither component was executed. We do not invent benchmark values or infer complementarity to V7; V7 lacks official-train OOF probabilities.

### Reference likelihood

The reference-LM redivide notebook extracts 24 Llama reference-model features as part of a pipeline that also uses GLM. No standalone reference-likelihood evaluation was produced. PB115's previous conditional GLM-pair result uses precomputed features; it does not provide genuine hidden-input scoring or resolve the GLM artifact blocker.

## Implementation and verification

Added `src/llmprint/v8_2/class_tagged.py` with a checked 54-feature summary, stable head probabilities and mass-preserving subset replacement; tests cover shapes, normalization and mass invariants. `pytest tests/v8_2 -q` passed (6 tests), and Ruff passed for the added module and tests. The stored-reference head replay described above completed successfully.

No eligible additional public reader was executed end-to-end on Kaggle GPU during this checkpoint. Previous V8 records document actual ModernBERT/DeBERTa diagnostic inference and an official-only ModernBERT grouped training run, but these are prior phase results, not V8.2 execution. A new public-reader run is held because the strongest newly supplied reader artifacts have unresolved training-data or package rights, and the CL5 selected checkpoints also have validation-selection leakage. We did not silently treat “public” or “other” as permission.

## Candidate decision

V7 is the only qualified candidate. Class-tagged GPT is the strongest small-system lead but remains held pending source-record and terms review, valid fusion evaluation, and a real offline Kaggle GPU diagnostic. CL5/CL6, L24/native Q8 and GSQ remain blocked or held for the specific reasons above. No V8.2 candidate qualifies for submission, and current quota is not known from the available CLI output.

## Reproduction

- Notebook inventory: `references/v8_2_public_notebooks/notebook_manifest.json`
- Extracted module hashes: `references/v8_2_public_notebooks/module_inventory.csv`
- Static findings: `research/v8_2/notebook_intelligence.md`
- Current scores: `reports/v8_2/submission_history.csv`
- Head test: `python -m pytest tests/v8_2 -q`
- Environment and run status: `reports/v8_2/execution_manifest.json`
