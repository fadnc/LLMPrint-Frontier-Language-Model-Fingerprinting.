# LLMPrint — Project Initialization and Repository Setup

## 1. Role

Act as a senior Machine Learning Engineer, NLP Research Engineer, and software architect. You are responsible for establishing a professional, research-oriented, reproducible machine learning repository for the Kaggle competition **Name That LLM**.

Project name: **LLMPrint**

Full title: **LLMPrint — Frontier Language Model Fingerprinting**

Competition URL: https://www.kaggle.com/competitions/name-that-llm

## 2. Project Objective

Build a competitive machine learning system capable of identifying the exact large language model responsible for generating a given text passage.

The project should eventually investigate:

- Fine-grained LLM authorship attribution.
- Stylometric fingerprinting.
- Character and word-level linguistic representations.
- Transformer-based text classification.
- Hierarchical provider and model classification.
- Prompt-invariant representation learning.
- Supervised contrastive learning.
- Model calibration and ensemble optimization.
- AI provenance and benchmark auditing.

The repository must serve three purposes:

1. Competitive Kaggle participation.
2. A professional AI/ML engineering portfolio project.
3. A foundation for a potential academic research publication.

## 3. Competition Specifications

- Training samples: 2,699.
- Unique training prompts: 150.
- Target classes: 18 frontier language models.
- Providers: OpenAI, Google, Anthropic, Qwen, ZAI and Moonshot AI.
- Passage length: approximately 40–250 words.
- Hidden test samples: approximately 4,000.
- Test prompts are entirely unseen during training.
- Evaluation metric: balanced accuracy.
- Final submission deadline: January 13, 2027.
- Entry deadline: January 6, 2027.
- Maximum Kaggle notebook runtime: 9 hours.
- Internet access disabled during submission.
- Freely and publicly available external data and pretrained models are permitted, subject to competition rules.
- Required submission filename: `submission.parquet`.

Training schema:

- `id`: unique passage identifier.
- `prompt_id`: anonymized prompt identifier.
- `text`: generated text passage.
- `model`: ground-truth authoring model.

Test schema:

- `id`
- `text`

Submission schema:

- `id`
- `model`

Valid target labels:

- gpt-5.5
- gpt-5.6-luna
- gpt-5.6-sol
- gpt-5.6-terra
- gpt-6-astra
- gemini-3.1-pro-preview
- gemini-3.6-flash
- gemini-3.7-flash
- gemini-3.8-flash
- claude-fable-5
- claude-opus-4-6
- claude-opus-4-8
- claude-opus-5
- claude-sonnet-5
- qwen3.8-max
- glm-5.3
- glm-5.3-flash
- kimi-k3

## 4. Initial Repository Inspection

The Git repository has already been initialized.

Before performing any modifications:

- Inspect the current working directory.
- Inspect existing files and directories.
- Check Git status.
- Identify the operating system and available Python environment.
- Check whether competition datasets already exist locally.
- Preserve existing files and user-created content.
- Do not reinitialize Git.
- Do not create an unnecessary nested project root.
- Do not delete or overwrite existing work without justification.
- Do not commit or push changes automatically.

Use the existing repository root as the project root.

## 5. Directory Architecture

Create the following directory structure. Adapt only where existing repository content requires it.

```text
LLMPrint/
├── README.md
├── AGENTS.md
├── ROADMAP.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── .gitignore
├── .gitattributes
├── .env.example
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
│
├── configs/
│   ├── base.yaml
│   ├── data.yaml
│   ├── validation.yaml
│   ├── features/
│   ├── models/
│   └── experiments/
│
├── data/
│   ├── README.md
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   ├── external/
│   └── splits/
│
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
│
├── src/
│   └── llmprint/
│       ├── __init__.py
│       ├── constants.py
│       ├── data/
│       │   └── __init__.py
│       ├── preprocessing/
│       │   └── __init__.py
│       ├── features/
│       │   └── __init__.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── classical/
│       │   ├── transformers/
│       │   ├── hierarchical/
│       │   └── contrastive/
│       ├── training/
│       │   └── __init__.py
│       ├── evaluation/
│       │   └── __init__.py
│       ├── inference/
│       │   └── __init__.py
│       └── utils/
│           └── __init__.py
│
├── scripts/
│   ├── README.md
│   └── check_environment.py
│
├── experiments/
│   ├── README.md
│   ├── registry.csv
│   ├── baselines/
│   ├── stylometry/
│   ├── transformers/
│   ├── hierarchical/
│   ├── contrastive/
│   ├── ensembles/
│   └── ablations/
│
├── artifacts/
│   ├── checkpoints/
│   ├── vectorizers/
│   ├── embeddings/
│   ├── oof_predictions/
│   ├── metrics/
│   └── submissions/
│
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── daily_logs/
│   ├── experiment_log.md
│   └── findings.md
│
├── research/
│   ├── README.md
│   ├── literature_review.md
│   ├── research_questions.md
│   ├── hypotheses.md
│   ├── methodology.md
│   ├── references.bib
│   └── paper/
│
├── docs/
│   ├── architecture.md
│   ├── competition.md
│   ├── dataset.md
│   ├── validation_strategy.md
│   ├── feature_catalog.md
│   ├── model_registry.md
│   ├── reproducibility.md
│   └── kaggle_submission.md
│
├── kaggle/
│   ├── README.md
│   └── submission.ipynb
│
└── tests/
    ├── __init__.py
    ├── unit/
    ├── integration/
    └── fixtures/
```

Use `.gitkeep` files where necessary to preserve empty directories in Git. Add `__init__.py` files to Python package directories.

Do not generate dozens of empty Python implementation modules prematurely.

## 6. README.md

Create a professional GitHub README containing:

- Project title and description.
- Competition overview.
- Problem formulation.
- Research motivation.
- Dataset specifications.
- Proposed architecture using a Mermaid diagram.
- Planned modeling approaches.
- Validation methodology.
- Evaluation metric and mathematical formulation.
- Repository structure.
- Installation instructions.
- Dataset placement instructions.
- Local development workflow.
- Kaggle submission requirements.
- Research objectives.
- Current project status.
- Dataset attribution and licensing information.

Clearly distinguish planned work from completed work.

Do not fabricate performance metrics, leaderboard rankings, experimental findings or research novelty.

Avoid unnecessary emojis, decorative badges and marketing language.

## 7. AGENTS.md

Create a comprehensive persistent instruction file for future AI coding agents working on this repository.

The file must enforce the following principles.

### Engineering standards

- Use modular, maintainable Python code.
- Prefer reusable source modules over duplicated notebook implementations.
- Use type hints and meaningful docstrings.
- Follow PEP 8.
- Use pathlib for filesystem operations.
- Use configuration-driven experiments.
- Avoid hardcoded absolute paths.
- Support Windows and Linux environments.
- Maintain compatibility with Kaggle offline execution.

### Machine learning standards

- Never use random row-level splitting as the primary validation method.
- Always group validation by `prompt_id`.
- Use StratifiedGroupKFold with five folds as the initial validation strategy.
- Verify zero prompt overlap between training and validation.
- Fit vectorizers, scalers, feature selectors and learned preprocessing exclusively on training folds.
- Preserve punctuation, formatting, whitespace and linguistic characteristics in raw text.
- Treat text length as a potential confounding variable.
- Do not use identifiers as predictive features.
- Use balanced accuracy as the primary metric.
- Record per-class recall, macro F1 and confusion matrices.
- Save out-of-fold predictions for ensemble development.
- Never use hidden test labels or attempt to reconstruct them.
- Never optimize solely against public leaderboard performance.

### Research standards

- Define hypotheses before conducting experiments.
- Maintain reproducible experiment configurations.
- Record both successful and unsuccessful experiments.
- Distinguish observations from interpretations.
- Conduct ablation studies.
- Investigate prompt and topic generalization.
- Evaluate performance across passage-length ranges.
- Report limitations and potential confounders.
- Never fabricate citations or results.

### Agent execution standards

- Inspect existing implementations before making changes.
- Work incrementally.
- Explain major architectural decisions.
- Run relevant tests after implementation.
- Do not silently suppress errors.
- Do not modify unrelated files.
- Update documentation when behavior changes.
- Maintain daily development logs.
- Do not proceed to subsequent development phases without explicit user approval.

## 8. Configuration Files

Create initial YAML configuration files with sensible defaults.

`configs/base.yaml` should contain:

- Project name.
- Random seed: 42.
- Relative data and artifact paths.
- Logging configuration.
- Device selection: auto.
- Experiment tracking configuration.

`configs/data.yaml` should contain:

- Training filename.
- Test filename.
- Sample submission filename.
- Text column.
- Target column.
- Group column.
- ID column.
- Expected number of classes.
- Kaggle input directory.

`configs/validation.yaml` should contain:

- Strategy: stratified group k-fold.
- Number of folds: 5.
- Shuffle: true.
- Random seed: 42.
- Group column: prompt_id.
- Primary metric: balanced accuracy.
- Secondary metrics: macro F1 and per-class recall.

Do not assume the actual dataset matches every expected statistic until the dataset audit is completed.

## 9. Python Constants

Implement a minimal `src/llmprint/constants.py` containing:

- All 18 valid model labels.
- Mapping from model labels to provider families.
- Provider names.
- Number of classes.
- Expected training and test column names.
- Default random seed.
- Required submission filename.

Ensure label ordering is deterministic and documented.

Do not implement training or inference logic at this stage.

## 10. Dependencies and Environment

Target Python 3.11 unless the existing environment requires another compatible version.

Separate dependencies into core, optional deep learning and development groups where practical.

Core dependencies may include:

- numpy
- pandas
- scipy
- scikit-learn
- matplotlib
- seaborn
- pyarrow
- pyyaml
- joblib
- tqdm
- regex

Additional modeling dependencies may include:

- catboost
- lightgbm
- xgboost
- nltk
- textstat

Optional deep learning dependencies:

- torch
- transformers
- datasets
- accelerate
- sentence-transformers
- safetensors

Development dependencies:

- pytest
- ruff
- black
- jupyterlab
- ipykernel
- nbformat

Configure `pyproject.toml` for the `src` package layout and editable installation.

Do not blindly install all dependencies or download large pretrained models. Do not replace an existing CUDA-enabled PyTorch installation.

Create an environment-checking script that reports:

- Python version.
- Operating system.
- Available RAM, where detectable.
- Installed core packages.
- PyTorch availability, if installed.
- CUDA availability, if applicable.
- GPU name and available VRAM, where detectable.
- Dataset file availability.

The script must handle missing optional dependencies gracefully.

## 11. Git Configuration

Create a comprehensive `.gitignore` covering:

- Virtual environments.
- Python caches.
- Notebook checkpoints.
- IDE-specific files.
- Environment variables and credentials.
- Kaggle API tokens.
- Raw and processed datasets.
- Model checkpoints.
- Large embeddings.
- Generated predictions.
- MLflow artifacts.
- Temporary files.
- Generated submission files.

Preserve relevant documentation, configuration files, notebooks and `.gitkeep` files.

Do not track competition datasets or large binary artifacts by default.

Create `.gitattributes` to maintain consistent text-file line endings across Windows and Linux.

Do not automatically introduce Git LFS.

## 12. Notebook Initialization

Create valid Jupyter notebooks using nbformat or another appropriate notebook-generation mechanism.

Every notebook must contain:

- A clear title.
- Its objective.
- Relevant research questions.
- Expected inputs.
- Expected outputs.
- Planned methodology.
- Validation considerations.
- Completion criteria.
- A section for findings and limitations.

At this stage, notebooks should contain structured Markdown scaffolding only, except for minimal environment or path initialization where necessary.

Do not implement the full experiments yet.

## 13. Research Documentation

Initialize the research directory around the provisional research title:

**Beyond Semantic Content: Prompt-Invariant Stylometric Fingerprinting of Frontier Large Language Models**

Create research questions addressing:

- Whether frontier LLMs exhibit distinguishable linguistic fingerprints.
- Whether character-level features generalize across unseen prompts.
- Whether provider-level classification is easier than exact-model attribution.
- Whether hierarchical learning improves fine-grained attribution.
- Whether contrastive learning reduces dependence on prompt semantics.
- How attribution accuracy changes with passage length.
- Whether combining stylometric and neural representations improves generalization.

Document these as research questions and hypotheses, not established findings.

Do not invent academic references. Leave the bibliography ready for a later literature review.

## 14. Experiment Registry

Initialize `experiments/registry.csv` with the following columns:

```text
experiment_id,date,model_name,feature_set,config_path,seed,n_folds,balanced_accuracy_mean,balanced_accuracy_std,macro_f1,training_time_seconds,artifact_path,git_commit,status,notes
```

Do not populate it with fabricated experiments.

Create documentation describing experiment naming conventions, artifact storage and reproducibility requirements.

## 15. Development Roadmap

Create `ROADMAP.md` containing the following phases:

### Phase 0 — Repository initialization

- Directory architecture.
- Environment configuration.
- Documentation.
- Research planning.

### Phase 1 — Dataset audit

- Schema verification.
- Missing values.
- Duplicate detection.
- Prompt-model coverage.
- Class distribution.
- Passage-length analysis.
- Manual same-prompt comparisons.

### Phase 2 — Validation and classical baselines

- Grouped cross-validation.
- Random and majority-class baselines.
- Character TF-IDF.
- Word TF-IDF.
- Logistic regression.
- Linear SVM.

### Phase 3 — Stylometric fingerprinting

- Linguistic feature engineering.
- Punctuation and formatting features.
- Readability and lexical diversity.
- CatBoost and LightGBM.
- Feature importance and ablation.

### Phase 4 — Neural representation learning

- Frozen transformer embeddings.
- Transformer fine-tuning.
- DeBERTa and RoBERTa experiments.
- Model regularization.

### Phase 5 — Advanced research

- Hierarchical classification.
- Multitask learning.
- Supervised contrastive learning.
- Prompt-invariant representation learning.
- Rule-compliant external data investigation.

### Phase 6 — Ensemble optimization

- Out-of-fold probability predictions.
- Probability calibration.
- Ensemble weight optimization.
- Class-specific error analysis.

### Phase 7 — Final submission and research reporting

- Offline inference.
- Kaggle notebook validation.
- Submission schema verification.
- Runtime benchmarking.
- Final ablation studies.
- Research report and portfolio documentation.

Include dependencies, deliverables and completion criteria for every phase.

## 16. Verification

After completing the initialization:

- Verify the directory structure.
- Validate YAML syntax.
- Validate pyproject.toml.
- Validate every generated notebook.
- Verify Python package imports where dependencies permit.
- Verify all 18 model labels are present and unique.
- Verify provider mappings.
- Inspect Git status.
- Check that datasets, credentials and checkpoints are appropriately ignored.
- Check for accidental absolute paths.
- Check documentation for unsupported claims.

Do not claim that a verification passed unless it was actually executed.

## 17. Final Output

Return a structured initialization report containing:

1. Summary of completed work.
2. Final repository tree.
3. Files created and modified.
4. Environment inspection results.
5. Verification results.
6. Architectural decisions and their rationale.
7. Missing dependencies or datasets.
8. Potential risks and limitations.
9. Recommended next commands.
10. Readiness assessment for Phase 1.

Create `reports/daily_logs/day_00.md` documenting the initialization process.

## 18. Scope Restriction

This task is strictly **Phase 0: Repository Initialization**.

Do not:

- Train machine learning models.
- Fine-tune transformers.
- Download large models.
- Generate synthetic training data.
- Perform extensive dataset analysis.
- Submit anything to Kaggle.
- Commit or push changes.
- Build a frontend, dashboard or API.
- Begin Phase 1 automatically.

Prioritize correctness, maintainability, reproducibility and research quality over speed.

Complete the repository initialization, provide the verification report, and stop. Wait for my approval before beginning Phase 1.