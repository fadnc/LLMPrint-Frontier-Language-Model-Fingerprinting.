# LLMPrint — Frontier Language Model Fingerprinting

LLMPrint studies exact language-model attribution for Kaggle’s [Name That LLM](https://www.kaggle.com/competitions/name-that-llm). Given a passage, the classifier predicts one of 18 authoring models across OpenAI, Google, Anthropic, Qwen, ZAI, and Moonshot AI. The research asks whether stylistic signals survive changes in topic and prompt and can support AI provenance and benchmark audits.

See the [project and architecture guide](docs/LLMPrint_Project_Guide.md) ([PDF](docs/LLMPrint_Project_Guide.pdf)) and the [deployment history](docs/KAGGLE_DEPLOYMENT_HISTORY.md) for the implemented V1?V4 releases, infrastructure, and measured Kaggle results.

## Data and evaluation

The project brief lists 2,699 training passages from 150 prompts, passages of roughly 40–250 words, and about 4,000 test passages from unseen prompts. Official training expects `id`, `prompt_id`, `text`, and `model`. Test expects `id` and `text`. Only passage text is an input to the classifier. See [competition planning details](docs/competition.md) and [dataset placement](docs/dataset.md).

The initial design uses five shuffled stratified group folds by `prompt_id` with seed 42. All learned transformations fit within each training fold. Balanced accuracy averages per-class recall across the evaluated classes.

$$
\mathrm{BA} = \frac{1}{K}\sum_{k=1}^{K}\frac{TP_k}{TP_k+FN_k}
$$

Report class support, macro F1, per-class recall, confusion matrices, and out-of-fold predictions. [Validation design](docs/validation_strategy.md)

## Planned architecture

```mermaid
flowchart LR
    A[Official training data] --> B[Dataset audit]
    B --> C[Prompt grouped folds]
    C --> D[Fold-local features and classifiers]
    D --> E[Out-of-fold evaluation]
    E --> F[Model selection and calibration]
    F --> G[Offline inference]
    H[Official test passages] --> G
    G --> I[submission.parquet]
```

Start with character and word TF-IDF and linear classifiers. Compare stylometric features, frozen embeddings, and transformer fine-tuning. Test hierarchical provider supervision, contrastive objectives, prompt invariance, calibration, and ensembles. Compare passage-length bands and register ablations. [Research questions](research/research_questions.md)

## Local setup

Use Python 3.11 for new environments. Activate an existing compatible environment or create one with `python -m venv .venv`. On Windows PowerShell use `.venv\Scripts\Activate.ps1`. On Linux use `source .venv/bin/activate`.

```sh
python -m pip install -e ".[dev]"
python scripts/check_environment.py
```

Core installs use `python -m pip install -e .`. The optional extras are `modeling` and `deep-learning`. Keep a working CUDA-enabled PyTorch installation when preparing a GPU environment.

The Kaggle provenance download is kept in `data/external/extras-anonymous/` for later experiments. The `python -m llmprint [CSV_PATH]` command summarizes a training CSV and defaults to the official `data/raw/train.csv`. Use [configs](configs/) and record future runs in the [registry](experiments/registry.csv).

## Repository layout and status

- `src/llmprint/` for shared Python code and the label taxonomy
- `configs/`, `data/`, and `artifacts/` for configuration, local input, and generated files
- `notebooks/`, `experiments/`, and `reports/` for analysis plans and experimental records
- `research/`, `docs/`, and `kaggle/` for research design, technical notes, and submission workflow

The V1 smoke sprint established the official grouped baseline and offline submission workflow. V2 evaluates verified external inputs, frozen authorship embeddings, prompt-aware contrastive training, and soft text-only topic reranking. See the [V2 report](reports/v2/final_report.md) and [runbook](docs/smoke_v2.md). The [V1 report](reports/smoke_final_report.md) records the original results.

## Submission and attribution

The project brief specifies an offline Kaggle notebook with a nine-hour budget and a `submission.parquet` file containing `id` and `model`. Confirm the official terms before using external assets or submitting. [Submission checklist](docs/kaggle_submission.md)

The existing external dataset, *Name That LLM – 13k API Responses with Provenance*, is published by `alisheryusufov` under CC BY 4.0. Credit the publisher and describe alterations if redistributing it. WordNet attribution accompanies the download. Verify official competition data terms separately. [External dataset](https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [WordNet terms](data/external/extras-anonymous/WORDNET_LICENSE.txt)
