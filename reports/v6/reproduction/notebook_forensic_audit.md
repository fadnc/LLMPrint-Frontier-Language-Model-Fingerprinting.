# Reference notebook forensic audit

## File identity

The supplied root notebook contains 64 cells and has SHA-256 5459295c87b43b8d4b11e586bb08b70e7c1e5d112c2608ddece410ac43d02e1e. The audit extracted 18 writefile Python modules to an isolated directory and recorded individual hashes. It preserved the notebook byte-for-byte. Its own reported public score is inconsistent: the title/abstract state 0.729, while the credited parent-pipeline section says 0.730. Both are author-reported and unverified here. The 64.65% three-reader replay, 69.46% replay with decision stages, and GLM 0.568–0.996 conditional sibling accuracy are also unverified claims.

## Executable architecture

The competition scoring path first combines a stack of fine-tuned and frozen neural readers across 18 labels. The exact member weights and conditional family gates are defined in comp_stack.py. Members include Qwen3 and Qwen2.5 LoRA readers, two-stage encoders, DeBERTa and ELECTRA checkpoints, OLMo2 components, an UltraBERT sequence classifier, native multi-depth models, and ATLAS. It then applies a batch Sinkhorn adjustment. Rows with high combined GLM-5.3 and Flash probability enter a ranked queue. llama.cpp scores the selected passages under separate 19-segment GLM-5.3 and six-segment GLM-5.3 Flash IQ3-XXS checkpoints. A learned PB115 likelihood head and a position-ramped GLM log-odds correction update scores. The last decision stage adds sibling residual, sibling odds and audited typography and quote masks.

The exact active ensemble is larger than the three Qwen/Llama readers described in the explanatory replay. It dynamically looks up optional heads and backbones, and comp_stack.py contains many alternative trained weights and fallback paths. A valid full reproduction must record actual members that load and rows scored by each.

## Preview versus scoring

In cell 7, FAST_COMMIT becomes true if KAGGLE_IS_COMPETITION_RERUN is absent and the visible test CSV has fewer than 50 rows. That branch immediately writes gpt-5.5 placeholders. Cell 11 later forces the variable false during competition reruns. In preview mode cell 37 replaces the placeholders with a char 3–5-gram LinearSVC fit on all 2,699 labeled official rows, and cells 38–39 audit quote masks and the output schema. The public notebook output confirms a 3-row preview with the fast path. It does not execute the large readers or likelihood models. The notebook's displayed source mounts and input checks run, but they do not demonstrate end-to-end inference.

In scoring mode, cells 9–11 validate attachments and then create inference modules. Cells 12–26 write the modules. Cells 27–33 run the S10 reader stack and embedded GLM pipeline. Cells 34–36 perform final probability and decision refinement. Cell 37 is fast-path-only. Cells 38–39 complete scoring-mode checks and submission validation. Cells 45–59 render offline figures and are not part of model inference.

## Dependencies and safety

Kaggle metadata declares an NVIDIA T4 accelerator, 27 dataset versions, 10 notebook versions and nine model versions, in addition to the competition. The cell-8 source validator enumerates 27 datasets, ten notebook dependencies, nine model sources, PB115's four required files and all 25 GGUF segments. It prints 47 mounted Kaggle sources when successful. Other cells independently require 35 source slugs and nine base model instances. The checks are partly duplicative and not identical.

Runtime code performs recursive searches for config.json, model heads, LoRA checkpoints, fold checkpoints and public-pool files. Although some lookups rank known mount prefixes, other paths take the first glob hit. Duplicate or revised attachments may change which weight loads. Cell 11 also expects the old Jamesliebel mirror names inside its mount-path remapping, while cell 8 explicitly requires the Jinghengwu source slugs. This is a mount-resolution risk that must be reconciled before reproduction.

The embedded base64/gzip payload in cell 32 expands to five reviewed archive entries. Their paths are relative, all are regular files, four are Python modules and one is JSON. Python syntax was parsed and the files were recorded under references/ntl_queue_ramp/embedded_payload. The payload was not executed. The main notebook installs offline wheels through a subprocess, invokes subprocess pipelines, uses torch.load for dynamically discovered heads, and enables trust_remote_code=True for UltraBERT. Those paths require source and artifact provenance review before execution. There is no reviewed checksum for the referenced wheels in the notebook.

## Data and evaluation integrity

The narrative claims honest prompt-grouped OOF for its offline study, but this refers to an external replay harness that is absent from the supplied 64-cell notebook. The notebook itself contains only plots, reported aggregates, and the inference-time sources. Its full reader checkpoints and their fold-training exclusions are not supplied as verifiable manifests here. PB115 likelihood features are raw per-passage model scores and can be evaluated with fold-local classifier fitting if row alignment and provenance hold. Features alone do not establish unbiased reader OOF.

We downloaded PB115's public CC0-1.0 dataset, checked the archive paths, and audited its shapes. Both raw GLM feature tables contain exactly 2,699 unique IDs and align in the same order with the official training CSV. The paired parquet has 2,699 rows and 61 numeric features indexed by those same IDs. This verifies row alignment. It does not prove the feature-generation implementation, target-model revision, or lack of upstream prompt-level choices. The full metadata and specification are preserved alongside the source.

Kaggle's competition description permits freely and publicly available external data. That does not independently clear every original corpus, model license, adapter-training source, or third-party terms. The notebook's external generation corpora, adapters, heads, wheels and model sources need separate eligibility review. The source claims and references are recorded as attribution, not verification.

The notebook credits its parent pipeline to mathleteutd v8 and lists upstream model, data, and software contributions by CHEN Han (`concyclics`), Dhruv Tibarewal, Nuri Dudak, Nishant Dahal, `vnton37nguyn`, Lucas Boesen, `crtproduction`, Qwen, Z.ai, and llama.cpp/ggml. These remain third-party assets and are attributed as such. The notebook states that its contribution is an additional typography mask pass. Verify each dataset license, model terms, adapter training source and redistribution rights before use.

## Reported claims and next reproduction gate

The notebook reports public score 0.729, but its attached output is a 3-row preview. Competition submission history inside markdown is not an independently retrieved score for this local notebook version. The current authenticated account still identifies V5 at 0.409 as our verified production result. We have not uploaded this notebook or submitted it.

Before a full or reduced reproduction, pin exact source versions and resolve ambiguous mounts, audit reader and adapter training provenance, validate the public wheels and torch.load files, then run a genuine private Kaggle diagnostic with all declared inference stages. Public predictions without verifiable fold exclusions are in-sample and cannot be used as OOF evidence.
