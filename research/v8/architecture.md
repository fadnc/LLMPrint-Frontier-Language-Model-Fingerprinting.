# V8 architecture

## Research design

V8 keeps the verified V7 Qwen3 two-reader pipeline as an immutable rollback
candidate and tests bidirectional encoder readers as complementary components.
The first candidates are ModernBERT-large and a DeBERTa-v3-large classifier.
The public attachment is approximately 1.67 GB across the two weight files;
that disk footprint is not a simultaneous VRAM requirement. Models will be
loaded and released sequentially after the two-reader diagnostic.

## Candidate flow

Passage
  - V7: four-view lexical SVC + Qwen3-8B/14B LoRA feature classifiers
  - ModernBERT-large, 18-way classifier
  - DeBERTa-v3-large, 18-way classifier
    -> class-name alignment and probability validation
    -> fixed log-probability fusion (exploratory; not OOF-qualified)
    -> 18-class prediction and exact submission validation

The first diagnostic only measures genuine encoder execution and resource
use. It uses the interactive test passage and label-free text batches sampled
from the official training text solely for throughput and schema checks. No
accuracy is computed from those batches because the released checkpoints were
fine-tuned on the official training set.

## Provenance boundary

The encoder publisher reports 0.569 ModernBERT and 0.523 DeBERTa prompt-grouped
OOF balanced accuracy and a 0.624 score for a different ensemble built on a
0.620 public Qwen/lexical base. These are publisher-reported. The released
encoder dataset contains one full model per encoder, not fold checkpoints or
OOF arrays. Thus those claims cannot be reproduced from the attached model
weights and do not establish unbiased V8 validation. The dataset description
lists 45 public passage sources, with most but not all claimed CC BY 4.0; its
own declaration is Apache-2.0 and the upstream encoder bases identify
ModernBERT as Apache-2.0 and desklib's detector as MIT. Source-level rights
still require review before any training reuse. Competition inference use is
recorded separately from redistribution and unbiased evaluation eligibility.

## Candidate fusion

The initial V8-A experiment uses a fixed weighted log-probability sum with
weights taken from the publisher's public ensemble (V7 1.0, ModernBERT 0.25,
DeBERTa 0.10). This is a testable deployment candidate, not a selected optimum;
the original weights were derived for a different base ensemble. It must not
be described as a validated blend until a permissible evaluation path is
established or a Kaggle score is returned.
