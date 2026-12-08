# Day 00 — Repository initialization

Date: 2026-12-08

## Dataset placement update

Moved the eight files from the extra Kaggle archive into `data/external/`, preserving its attribution documents. Updated the CSV inspector default and environment checker to use that directory. After the initial KaggleHub attempt stopped with `UnauthenticatedError`, the user placed the official files in `data/raw/`. Verified the headers and schema for `train.csv`, `test.csv`, and `sample_submission.parquet`, and updated the configuration and checker to match.

## Work completed

- Created 88 files and updated README.md, .gitignore, and pyproject.toml. The tree below includes preserved source and attribution files.
- Preserved the existing CSV inspector and external provenance files in place. Configured official data under data/raw with provisional Parquet filenames and a Kaggle mount.
- Initialized the package, deterministic label taxonomy, three YAML files, 13 research notebooks, one submission notebook, the empty experiment registry, roadmap, contributor guidance, and research and submission documentation.
- Chose five prompt-grouped folds as the validation contract because official evaluation is expected to use unseen prompts. Notebook plans keep reusable implementation in the source package.

## Environment

Windows 11, Python 3.12.10 in the existing virtual environment, and all 11 core packages available. A Python 3.11.15 installation was listed, but the launcher could not select it with `py -3.11`. Python 3.11 remains the reference for new environments. PyTorch 2.5.1+cu121 reported CUDA available on an RTX 3050 Laptop GPU with 3.2 of 4.0 GiB VRAM free. Windows reported about 0.6 GiB available RAM at inspection. No dependencies were installed. The installed pip emitted an invalid distribution warning for `~ip` during package inspection.

The checker found both training CSVs from the original Kaggle archive already extracted into data/. The bundled README and license identify that archive as *Name That LLM – 13k API Responses with Provenance*. The separately configured competition training, test, and sample submission paths were empty. The public Kaggle page did not expose readable rule text during inspection. Confirm competition filenames, rules, dates, licensing and external-data eligibility before using them in the workflow.

## Verification

Checked the expected file structure, parsed three YAMLs and pyproject.toml, validated all 14 notebooks with nbformat, compiled and imported Python packages with the source root on the import path, and compared ordered labels with PROMPT.md. Checked all provider assignments, configuration settings, and the empty registry. Checked Git ignore rules with representative local data, credentials, model and prediction files, and reviewed documentation for machine-specific paths and unsupported claims. The Kaggle mount is intentional.

## Phase 1 readiness

Phase 0 is complete. The local competition files are ready for a Phase 1 audit after user approval. Run `python scripts/check_environment.py` to check availability. Use `python -m pip install -e ".[dev]"` when preparing a fresh environment.

The CSV inspector now defaults to the official training file. The environment checker recognizes the provenance archive at its current location, `data/external/extras-anonymous/`.

## Repository tree

The tree covers project files and placeholders. Local dataset payloads, caches, the environment, and Git internals are omitted.

```text
.
├── .env.example
├── .gitattributes
├── .gitignore
├── AGENTS.md
├── artifacts/
│   ├── checkpoints/
│   │   └── .gitkeep
│   ├── embeddings/
│   │   └── .gitkeep
│   ├── metrics/
│   │   └── .gitkeep
│   ├── oof_predictions/
│   │   └── .gitkeep
│   ├── submissions/
│   │   └── .gitkeep
│   └── vectorizers/
│       └── .gitkeep
├── CHANGELOG.md
├── configs/
│   ├── base.yaml
│   ├── data.yaml
│   ├── experiments/
│   │   └── .gitkeep
│   ├── features/
│   │   └── .gitkeep
│   ├── models/
│   │   └── .gitkeep
│   └── validation.yaml
├── CONTRIBUTING.md
├── data/
│   ├── external/
│   │   └── .gitkeep
│   ├── interim/
│   │   └── .gitkeep
│   ├── LICENSE.txt
│   ├── processed/
│   │   └── .gitkeep
│   ├── raw/
│   │   └── .gitkeep
│   ├── README.md
│   ├── splits/
│   │   └── .gitkeep
│   └── WORDNET_LICENSE.txt
├── docs/
│   ├── architecture.md
│   ├── competition.md
│   ├── dataset.md
│   ├── feature_catalog.md
│   ├── kaggle_submission.md
│   ├── model_registry.md
│   ├── reproducibility.md
│   └── validation_strategy.md
├── experiments/
│   ├── ablations/
│   │   └── .gitkeep
│   ├── baselines/
│   │   └── .gitkeep
│   ├── contrastive/
│   │   └── .gitkeep
│   ├── ensembles/
│   │   └── .gitkeep
│   ├── hierarchical/
│   │   └── .gitkeep
│   ├── README.md
│   ├── registry.csv
│   ├── stylometry/
│   │   └── .gitkeep
│   └── transformers/
│       └── .gitkeep
├── kaggle/
│   ├── README.md
│   └── submission.ipynb
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_stylometric_eda.ipynb
│   ├── 03_validation_design.ipynb
│   ├── 04_tfidf_baseline.ipynb
│   ├── 05_stylometric_ml.ipynb
│   ├── 06_embedding_baseline.ipynb
│   ├── 07_transformer_training.ipynb
│   ├── 08_hierarchical_classification.ipynb
│   ├── 09_contrastive_learning.ipynb
│   ├── 10_prompt_invariance.ipynb
│   ├── 11_ensemble_optimization.ipynb
│   ├── 12_error_analysis.ipynb
│   └── 13_ablation_studies.ipynb
├── PROMPT.md
├── pyproject.toml
├── README.md
├── reports/
│   ├── daily_logs/
│   │   └── day_00.md
│   ├── experiment_log.md
│   ├── figures/
│   │   └── .gitkeep
│   ├── findings.md
│   └── tables/
│       └── .gitkeep
├── requirements-dev.txt
├── requirements.txt
├── research/
│   ├── hypotheses.md
│   ├── literature_review.md
│   ├── methodology.md
│   ├── paper/
│   │   └── .gitkeep
│   ├── README.md
│   ├── references.bib
│   └── research_questions.md
├── ROADMAP.md
├── scripts/
│   ├── check_environment.py
│   └── README.md
├── src/
│   └── llmprint/
│       ├── __init__.py
│       ├── __main__.py
│       ├── constants.py
│       ├── data/
│       │   └── __init__.py
│       ├── evaluation/
│       │   └── __init__.py
│       ├── features/
│       │   └── __init__.py
│       ├── inference/
│       │   └── __init__.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── classical/
│       │   │   └── __init__.py
│       │   ├── contrastive/
│       │   │   └── __init__.py
│       │   ├── hierarchical/
│       │   │   └── __init__.py
│       │   └── transformers/
│       │       └── __init__.py
│       ├── preprocessing/
│       │   └── __init__.py
│       ├── training/
│       │   └── __init__.py
│       └── utils/
│           └── __init__.py
└── tests/
    ├── __init__.py
    ├── fixtures/
    │   └── .gitkeep
    ├── integration/
    │   └── .gitkeep
    └── unit/
        └── .gitkeep
```
