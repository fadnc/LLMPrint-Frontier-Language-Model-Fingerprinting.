# Public reader review

| Artifact | Current evidence | Eligibility and evaluation status | Decision |
|---|---|---|---|
| nishantdahal/ntl-two-stage-lora + Qwen3 8B/14B | V7 release, Kaggle submission 59707527, score 0.586; 4,000-row rehearsal passed | Competition inference use verified through submission; released adapters trained on official rows, so no unbiased official-train evaluation | Preserve as champion |
| nuridudak/ntl-two-stage-encoders | Kaggle dataset metadata declares Apache-2.0; contains ModernBERT-large and DeBERTa-v3-large 18-way checkpoints; publisher reports 0.569/0.523 grouped OOF and a 0.624 different full blend | Dataset/license and inference provenance inspectable; exact OOF checkpoint-to-fold lineage not present in released files; not valid for scoring official train | Run GPU inference/resource diagnostic; conditional competition candidate |
| kaushikkaushik/ntl-honest-oof-l24-readers + dhruvtibarewal/nlm-l24-adapters-v5 | Public q14v5/q8v5/ll8v5 fold-log-probability tensors; arrays align to 2,699 official IDs and 18 classes; label-inferred fold mapping matches candidate sorted-prompt seed-0 round-robin mapping exactly | The supplied OOF dump script chooses each prompt's fold using true-label likelihood; original adapter trainer/fold manifest was unavailable. Treat published OOF metrics as unverified for unbiased evaluation. Underlying adapter metadata declares MIT; source-level external data/rights still need review. | Forensic replay only; do not tune or promote until original fold manifest and data provenance are independently confirmed |
| josephadamski/ntl-atlas-qwen3-8b-v1 | Explicit package says adapter weights/docs CC BY-SA 4.0, code Apache-2.0, Qwen3-8B-Base Apache-2.0; adapter trained five epochs on all official train | Competition inference candidate, not unbiased official-train evaluation; separate base weights needed | Defer until encoder diagnostic and compatible V7 integration are complete |
| pjmathematician/ultrabert-380m-ntl | Prior lineage audit found released checkpoints score 0.724–0.976 across every reconstructed held-out fold; public competition score 0.393 | OOF lineage unresolved and public score below V6/V7 | Rejected for V8 promotion |
| GLM-5.3 / GLM-5.3 Flash 395.70 GB segment mirrors | Previous audit found unknown license, absent source manifests/checksums and unverified conversion provenance | Blocked pending artifact lineage and applicable rights | No use in V8 production yet |

## Public leaderboard context

The user's project record identifies V7 Qwen as the verified LLMPrint champion
at 0.586. Kaggle submissions queried on 2026-12-12 confirm submission
59707527 for that score. Other notebooks may show higher author-reported
public scores; their scores do not establish LLMPrint reproduction, private
score, or valid internal evaluation.

The competition rules currently require notebook submissions, internet off,
and completion within nine hours, and permit freely/publicly available
external data including pretrained models. This does not replace review of a
particular artifact's license and provenance.
