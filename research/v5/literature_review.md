# V5 literature and encoder selection

- **Learning Universal Authorship Representations**, Rivera-Soto et al., EMNLP 2021. Author-level text episodes learn representations that transfer across tasks. The existing LUAR-MUD encoder remains the 512-dimensional authorship baseline. Human and cross-domain attribution do not establish separation of sibling frontier models. [Paper](https://aclanthology.org/2021.emnlp-main.70/) [Apache-2.0 checkpoint](https://huggingface.co/rrivera1849/LUAR-MUD)
- **Unsupervised Style Representation Learning for AI-Text Detection via Paraphrase Inversion**, Rivera Soto, Chen and Andrews, June 2026 preprint. Uses a fixed semantic encoder and paraphrase inversion to encourage a style representation. V5 preserves the existing frozen LUSR checkpoint and tests whether exact-model gradients improve over generic language representations. AI-text detection and exact-model prediction require different evidence. [Paper](https://arxiv.org/abs/2606.10099) [LUSR checkpoint](https://huggingface.co/rrivera1849/LUSR)
- **Supervised Contrastive Learning**, Khosla et al., NeurIPS 2020. A batch loss attracts same-class examples and separates different classes. V5's controlled adaptation would use cross-prompt positives with same-prompt model negatives, keeping cross entropy as a directly comparable control. The original image benchmark does not validate this sampling rule or guarantee transfer from small physical batches. [Paper](https://arxiv.org/abs/2004.11362)
- **LoRA**, Hu et al., ICLR 2022. Learns a low-rank weight update while keeping pretrained weights frozen. V5 tests rank 8 on query and value projections in the upper three DistilRoBERTa blocks. The baseline uses an identical tokenizer and pooling strategy. [Paper](https://arxiv.org/abs/2106.09685)
- **Domain-Adversarial Training**, Ganin et al., JMLR 2016. Adds an adversarial source classifier to discourage domain representation. V5 first measures source transfer using a locked Claude cohort. Suppressing source information can discard real attribution signals, especially when source routes and model labels correlate. [Paper](https://jmlr.org/papers/v17/15-239.html)

## Candidate backbones

| Checkpoint | Architecture and resource implication | Decision |
|---|---|---|
| [DistilRoBERTa](https://huggingface.co/distilbert/distilroberta-base) | Apache-2.0, six RoBERTa layers, about 82M parameters, byte-level BPE, standard Transformers offline path. Pin fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b. | Initial trainable pilot at 256 tokens |
| [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small) | Six layers and 44M non-embedding parameters plus about 98M embeddings, SentencePiece. Target modules differ from RoBERTa. | Deferred given bigger resident weight footprint |
| [RoBERTa-base](https://huggingface.co/FacebookAI/roberta-base) | MIT, 12 layers and approximately 125M parameters, byte-level BPE. | Deferred in favor of the distilled baseline |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Apache-2.0, approximately 149M parameters, higher context capacity. The long context is unlikely to justify the added cost before truncation or adaptation evidence. | Deferred |
| LUSR and LUAR | Existing offline V4 snapshots. The production LUAR path uses its own reviewed masked mean and projection. | Frozen controls and specialists |
