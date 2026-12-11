# Originality and attribution assessment

This paper is a longitudinal project study. It does not claim novel authorship features, pretrained encoders, LoRA, Sinkhorn normalization, or token-likelihood methods.

| Element | Attribution category | Manuscript treatment |
|---|---|---|
| Character/word TF-IDF and stylometric features | Established methods; LLMPrint implementation | Cite stylometry work; report benchmark-specific experiments only |
| LUSR/LUAR representations | Third-party pretrained encoders | Attribute encoder design/checkpoints to their authors; distinguish downstream heads |
| Contrastive learning | Established objective; project experiment | Describe the tested variant and its limited transfer evidence |
| Topic-neighbor and batch normalization stages | Public competition methods integrated in prior project variants | Treat as reproduced/implemented methods, not novel; report sensitivity and weak public transfer |
| PB115 paired GLM likelihood table | Third-party public feature artifact | Credit the publisher; describe conditional results as a precomputed-feature evaluation; extraction lineage is unresolved |
| Qwen3 backbone and V7 adapters/heads | Third-party public model and Kaggle artifacts | Attribute to Qwen team and artifact publisher; do not claim author training |
| V7 deployment integration and audit | LLMPrint project implementation | Claim only where supported by submitted notebook and manifests |
| Increase from 0.348 to 0.586 public score | Project-level external outcome | Verified through Kaggle history; not a controlled causal comparison or significance claim |
| UltraBERT apparent 0.897 | Invalidated diagnostic | Excluded from performance claims; retained only as a lineage failure case |
| Data provenance audit and batch replay analyses | Project-specific empirical work | Potential original empirical contributions, narrowly scoped and subject to report reproducibility |

No prose has been intentionally copied from cited papers or notebooks. Technical artifacts are cited separately from peer-reviewed literature. The exact upstream training lineage for the V7 adapters and raw PB115 extractor is not independently reconstructed. The paper therefore makes no novelty claim for either model component.
