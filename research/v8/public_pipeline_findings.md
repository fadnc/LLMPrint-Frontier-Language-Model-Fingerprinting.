# Public high-score pipeline: executable-path findings

## Scope

This is a source inspection of the locally attached `0-734-every-model-leaves-a-fingerprint.ipynb` and `0-702-soft-typography-glm-qwen3-8-27b-lora.ipynb`, plus the companion public L24 OOF notebook. It is not a reproduction of their competition result. Notebook prose contains multiple versioned recipes and public scores, so score claims are attributed to the notebook author and not treated as LLMPrint measurements.

## Active reader stack in the inspected 0.724 lineage

The notebook's documented active `MODELS` list is:

| Reader | Weight shown in the inspected call | Base family |
|---|---:|---|
| q14v5 | 3.0 | Qwen3-14B-Base, truncated to 27 layers |
| n14b_clean | 2.5 | Qwen3-14B-based adapters |
| q8v5 | 2.0 | Qwen3-8B-Base, truncated to 24 layers |
| ll8v5 | 1.0 | Llama 3.1 8B, truncated to 24 layers |
| q25_14 | 1.0 | Qwen2.5-14B |
| deb | 1.0 | DeBERTa reader |

The same notebook describes a separate native Qwen expert at 0.40 share and a Qwen3.8-27B GSQ3 expert at roughly 0.03–0.035 share, with disagreement guards. Its later GLM stage uses actual GLM-5.3 and GLM-5.3-Flash segment files, and PB115-trained probability/likelihood heads. The inspected source includes version-specific differences; the prose notes the 0.724-to-0.729 changes and must not be collapsed into a single unambiguous recipe.

## Components present but inactive or conditional

- ATLAS readout code is written, but the documented scorer call does not pass `--atlas_*` options and defaults to `atlas_mode='off'`.
- SVC, TF-IDF, and distortion core votes are smoke-tested but have zero blend weights in the cited configuration.
- The complementary CPU stack is run in some versions but set to zero blend weight in the 0.724 configuration.
- The public notebook documents a `FAST_COMMIT` path for interactive commits, while the competition rerun is intended to execute the scoring path. A successful small interactive preview therefore does not establish full hidden-run execution.
- Prompt-group reconstruction, Sinkhorn normalization, sibling residuals, guarded experts, and selective GLM scoring make this a batch-dependent system; those pieces need separate robustness evidence.

## L24 artifact opportunity and caveat

The 2.32 GB `dhruvtibarewal/nlm-l24-adapters-v5` dataset contains fold-named q14v5, q8v5, and ll8v5 adapter/head directories (`*_f0` through `*_f4`) as well as final adapters. Dataset metadata declares MIT and says its sources include competition training data plus external data. The original adapter training source and a fold manifest were not retrieved. The related public OOF dump supplies all-fold predictions but reconstructs each prompt's held-out fold using true-label likelihood. Its inferred mapping matches the sorted-prompt seed-0 round-robin split exactly, but this is not enough to accept its metrics as unbiased validation. See `reports/v8/l24_oof_forensic_audit.md`.

## Attribution and reproduction status

The inspected notebooks identify upstream authors and licenses for the Qwen/LoRA recipe, PB115 features, GLM likelihood stage, GSQ reader, and sibling residual. Those components remain third-party contributions. LLMPrint has not independently reproduced the public pipeline's reported 0.729 score. The locally completed V8 Qwen+ModernBERT work was a runtime and output-schema rehearsal only; it did not include a label-based score. The official-only ModernBERT grouped OOF candidate was rejected (BA 0.2241).

## Deployment decision

Do not submit the public stack as an LLMPrint V8 candidate yet. First resolve the base adapter fold manifest and training-source rights, acquire valid fold-specific predictions without label-informed fold recovery, and independently establish the selected readers' error complementarity. Keep GLM shards blocked until model revision, conversion lineage, license evidence, and notices are verified. V7 remains champion at 0.586.
