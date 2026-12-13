# V9 ModernBERT and DeBERTa artifact and rights review

## Separate determinations

| Dimension | Determination | Evidence and limitation |
|---|---|---|
| Artifact identity/integrity | Verified for the pinned Kaggle package version used by V8 diagnostics | The package metadata, runtime manifest, and per-file SHA-256 values are recorded in `research/v8/kaggle_output/v8_encoder_manifest.json`. The exact checkpoint files were loaded offline in private Kaggle diagnostics. |
| Model licenses | Publisher-declared permissive licenses | Kaggle package `nuridudak/ntl-two-stage-encoders` declares Apache-2.0. The base ModernBERT-large model declares Apache-2.0. The upstream `desklib/ai-text-detector-v1.01` model declares MIT; the competition adapter package is the published source for the 18-class checkpoint. |
| Competition inference eligibility | Eligible under declared package license and competition rules | The official Name That LLM rules allow freely and publicly available external data, including pretrained models, with internet disabled. These models will be used as mounted inference artifacts, not redistributed. This determination relies on the publisher's Apache-2.0 package declaration; it is not a legal opinion about upstream source datasets. |
| Redistribution | Not planned | The notebooks attach the public dataset and do not republish encoder weights. Source-level attribution is retained. |
| Unbiased official-train evaluation | Not eligible from the released full-data checkpoints | The publisher states the readers were adapted on all 2,699 official rows after external training. They cannot be treated as unseen predictions on those rows. V7 also lacks aligned OOF predictions, so V7-reader complementarity cannot be estimated from official OOF. |
| Runtime readiness | Established for readers individually; partially for combined systems | V8 measured ModernBERT and DeBERTa through 4,000 and 6,000 passages, and V7+ModernBERT through a 4,000-row rehearsal. V9-A's V7+ATLAS hidden competition execution completed. The exact V9-B/C combined recipes still require a private diagnostic. |
| Training-data provenance | Publisher-described, not fully independently verified | The package describes a 122,425-passage external pool assembled from 45 public sources, says most sources are CC BY 4.0, and provides a source/count table. The V6 forensic audit found original source terms and row-level records were not independently verified for the full set. We do not reuse or redistribute the source corpus. |

## Decision

The V8 review treated incomplete source-pool provenance as a blanket blocker for any use. That conflated training-data provenance with checkpoint inference eligibility. The released package explicitly declares Apache-2.0 for the checkpoint package, and the competition explicitly permits freely available pretrained models. On that basis, use for private competition inference is allowed under the declared artifact license, with the source-provenance caveat retained. We do not claim that all 45 source licenses or provider output-use terms have been independently cleared, and we do not reuse the pool for new training.

This distinction does not create valid OOF results. The publisher reports external training followed by official-data adaptation. Full-data encoder predictions on official rows remain in-sample. We will not use the publisher's metrics as our validation or train learned V7 fusion weights from them.

## Runtime evidence already available

- ModernBERT-large: 4,000 passages in 39.04 s; 6,000 in 65.82 s.
- DeBERTa-v3-large: 4,000 passages in 47.62 s; 6,000 in 72.40 s.
- V7 + ModernBERT runtime rehearsal: 4,000 passages completed in 1,319.38 s.
- Both readers were previously loaded offline and produced finite, class-aligned probabilities.

These records establish individual reader execution, not attribution accuracy or full V9-B/C runtime. See `reports/v8/final_report.md` and `research/v8/kaggle_output/v8_encoder_runtime.csv`.

## Sources

- Kaggle dataset and publisher description: https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders
- Kaggle competition rules: https://www.kaggle.com/competitions/name-that-llm/overview/description
- ModernBERT model card/license: https://huggingface.co/answerdotai/ModernBERT-large
- DeBERTa detector model card/license: https://huggingface.co/desklib/ai-text-detector-v1.01
