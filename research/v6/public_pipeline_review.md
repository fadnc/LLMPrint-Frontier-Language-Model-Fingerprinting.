# Public queue-ramp pipeline review

## Provenance and scope

The supplied notebook is preserved unchanged at `references/ntl_queue_ramp/original/ntl-0730-queue-ramp.ipynb`. Its SHA-256 is `5459295c87b43b8d4b11e586bb08b70e7c1e5d112c2608ddece410ac43d02e1e`. The local copy contains 64 cells; all 18 notebook-written Python files were statically extracted and hashed. The author-reported 0.729 score and grouped replay results remain claims until separately verified.

The executable scoring recipe is a large reader ensemble, followed by batch Sinkhorn adjustment, selective GLM-5.3/GLM-5.3-Flash likelihood scoring, a PB115 likelihood classifier, and additional probability/typography decision stages. The exact reader inventory and weights are in `reports/v6/reproduction/component_registry.csv`; the source/dependency inventory is in `dependency_registry.csv`.

## Preview execution warning

The interactive path detects fewer than 50 test rows and, unless Kaggle sets `KAGGLE_IS_COMPETITION_RERUN`, activates `FAST_COMMIT`. It first writes placeholder predictions and later replaces them with a character n-gram LinearSVC preview. It skips the production reader and likelihood pipeline. Therefore a successful three-row saved execution does not reproduce the architecture or establish hidden-test readiness.

## Integrity and reproducibility risks

- Some artifact resolution uses recursive first-match searches, so duplicate mount contents can select different models.
- Cell 8 declares Jinghengwu GGUF dataset names while the scoring setup remaps legacy Jamesliebel mirror mounts. These source identities and file hashes need reconciliation.
- The notebook requires 27 dataset, 10 notebook and 9 model references according to metadata, while runtime validators and source code declare partly different mount lists.
- Public OOF claims have no accompanying fold-exclusion manifests for the reader checkpoints. Such predictions cannot be treated as valid OOF without proof.
- Dynamic PyTorch checkpoint loading, an offline wheel installer, subprocess inference and `trust_remote_code=True` are present. The pipeline was not run locally and extracted source was not executed.
- Competition description permits free, publicly available external data and pretrained models, but that does not resolve each dataset's license, upstream terms, or training-data provenance. See the [competition description](https://www.kaggle.com/competitions/name-that-llm/overview/description).

## Attribution

The notebook and its 18 extracted modules are third-party reference material. They remain under `references/ntl_queue_ramp/`, with their original text, cell numbers and checksums. They must not be described as LLMPrint-authored code. Review the original notebook's Credits and each upstream artifact's license before redistribution or adaptation.

## Reproduction gates

1. Verify each required Kaggle source, exact version, license and checksums.
2. Reconcile the source and mirror GGUF mount mappings.
3. Verify the PB115 feature generator and preserve fold-local fitting.
4. Benchmark the GLM specialist before attaching large readers.
5. Run a private Kaggle diagnostic that explicitly invokes production inference, not FAST_COMMIT.
6. Keep reference reproduction, hybrid results and original generative-proxy experiments as distinct tracks.

No public architecture notebook has been uploaded or submitted by this audit.
