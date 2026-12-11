# V6-G generative proxy gate

## Proposed experiment

The proposed experiment would fit one causal language-model adapter per Claude label using public Claude-generated passages, then use per-adapter likelihoods to identify the source model. This is a form of generative imitation/distillation of Anthropic models, not merely a discriminative authorship classifier.

## Decision: do not train without explicit authorization

Anthropic's current Help Center says its Terms do not allow use of Claude Outputs to train models that compete with Anthropic's own services: [Can I use my Outputs to train an AI model?](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model). The V6-G objective is specifically to train model-specific Claude proxies. The external dataset records do not include the original customer terms, an explicit provider exception, or proof that every output was generated under a compatible license. Public availability and Kaggle competition eligibility do not resolve that missing authorization.

Accordingly, V6-G adapter training, likelihood extraction and proxy-model selection are blocked. Do not download a base model for this purpose, train an adapter, or use the locked 300-passage cohort. Reconsider only if the dataset publisher and generation source provide clear written rights or Anthropic provides explicit approval. The broader project may still evaluate a non-generative attribution classifier on data whose licenses and competition eligibility are verified.

This is a provenance/compliance gate, not a claim that a legal violation has occurred.
