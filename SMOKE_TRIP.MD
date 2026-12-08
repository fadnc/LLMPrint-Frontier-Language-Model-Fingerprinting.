# LLMPrint — Autonomous End-to-End ML Research and Competition Execution

## 1. Role and Mission

Act as a principal Machine Learning Engineer, NLP Research Scientist, Deep Learning Engineer, MLOps Engineer, and competitive Kaggle practitioner.

Your mission is to autonomously execute a complete end-to-end implementation of the LLMPrint project for the Kaggle competition **Name That LLM**.

Competition URL:
https://www.kaggle.com/competitions/name-that-llm

This is not a repository scaffolding task, a planning exercise, or a request for pseudocode.

You must implement, execute, evaluate, debug, optimize, and document a working machine learning system using the actual available dataset.

Complete as much of the entire competition lifecycle as the available data, computational resources, dependencies, and execution environment reasonably permit.

Work autonomously. Do not stop after each phase to request approval. Make reasonable technical decisions independently and document them.

Prioritize:

1. Valid experimental methodology.
2. Generalization to unseen prompts.
3. Balanced accuracy.
4. Competitive performance.
5. Reproducibility.
6. Computational efficiency.
7. Research quality.
8. Maintainable engineering.

Treat this as a comprehensive experimental sprint on an isolated Git branch.

---

## 2. Git Branch Isolation — Mandatory

Before modifying any files:

- Inspect the repository root.
- Read existing README.md, AGENTS.md, ROADMAP.md, configuration files, and relevant documentation.
- Execute `git status`.
- Identify the current branch and latest commit.
- Inspect existing uncommitted and untracked files.
- Preserve all existing user work.
- Never reset, discard, or overwrite unrelated changes.

Create and switch to a branch named exactly:

```bash
git switch -c smoke
```

If the branch already exists, inspect its state and switch to it safely.

If the repository has no initial commit, establish an appropriate initial branch state without accidentally tracking datasets, credentials, or large artifacts.

If uncommitted changes prevent a safe branch switch, preserve them using a non-destructive approach. Never use `git reset --hard` or forced checkout.

All experimental development must occur on `smoke`.

This task explicitly authorizes executing all development phases without the phase-by-phase approval requirement in the existing AGENTS.md, but only for this smoke branch.

Do not merge into main or master.

Do not push to a remote repository.

Create meaningful local commits at stable experimental milestones, excluding datasets, credentials, and large generated artifacts.

---

## 3. Competition Definition

The objective is to classify text passages according to the exact LLM that generated them.

Problem type:

- Supervised multiclass classification.
- Fine-grained authorship attribution.
- AI provenance.
- Prompt-invariant linguistic fingerprinting.
- Domain generalization.

Expected dataset:

- 2,699 training passages.
- 150 unique training prompts.
- 18 candidate language models.
- Approximately 4,000 hidden test passages.
- Passage lengths approximately 40–250 words.
- Test prompts do not occur in the training dataset.

Training columns:

- `id`
- `prompt_id`
- `text`
- `model`

Test columns:

- `id`
- `text`

Submission columns:

- `id`
- `model`

Primary metric: balanced accuracy.

Valid labels:

```text
gpt-5.5
gpt-5.6-luna
gpt-5.6-sol
gpt-5.6-terra
gpt-6-astra
gemini-3.1-pro-preview
gemini-3.6-flash
gemini-3.7-flash
gemini-3.8-flash
claude-fable-5
claude-opus-4-6
claude-opus-4-8
claude-opus-5
claude-sonnet-5
qwen3.8-max
glm-5.3
glm-5.3-flash
kimi-k3
```

Competition constraints:

- Final submission filename: `submission.parquet`.
- Kaggle notebook runtime must not exceed nine hours.
- Internet access must be disabled during scoring.
- External data and pretrained models must satisfy competition rules.
- Every test ID must appear exactly once.
- No missing predictions.
- No invalid class labels.

The interactive test file contains only example rows. Never assume its size represents the hidden test set.

---

## 4. Autonomous Execution Protocol

Execute the following phases sequentially, with adaptive branching based on actual experimental results.

For every phase:

1. Inspect the existing implementation.
2. Implement missing functionality.
3. Execute the implementation.
4. Validate outputs.
5. Record actual results.
6. Diagnose failures.
7. Correct implementation errors.
8. Continue to the next feasible phase.

Do not merely generate notebooks or scripts without executing them.

Do not fabricate scores, plots, training logs, experiment results, citations, or completion claims.

If an optional model or dependency is unavailable, record the blocker and continue with feasible alternatives.

If a fundamental blocker prevents meaningful execution, such as a missing training dataset, clearly report it rather than inventing data.

Maintain a machine-readable execution manifest recording completed, failed, skipped, and pending experiments.

Save checkpoints and intermediate artifacts so interrupted experiments can be resumed.

---

## 5. Phase 0 — Environment and Resource Inspection

Inspect:

- Operating system.
- Python version.
- Existing virtual environments.
- Installed dependencies.
- CPU model and available cores.
- Available RAM.
- GPU model.
- CUDA availability.
- GPU memory.
- Disk capacity.
- Existing pretrained model caches.
- Kaggle CLI availability.
- Dataset availability.

Adapt the computational strategy to actual hardware.

If running on a GPU with approximately 4 GB VRAM:

- Prefer lightweight pretrained encoders.
- Use dynamic padding.
- Use small batch sizes.
- Use gradient accumulation.
- Use mixed precision where supported.
- Enable gradient checkpointing where useful.
- Avoid unnecessary large-model downloads.
- Monitor peak memory.
- Fall back to frozen embeddings if fine-tuning is impractical.

Do not replace an existing CUDA-enabled PyTorch installation.

Install only necessary missing dependencies into an appropriate project environment.

Avoid system-wide dependency changes.

Create resource-aware configurations:

- `configs/experiments/smoke_fast.yaml`
- `configs/experiments/smoke_full.yaml`
- `configs/experiments/kaggle_gpu.yaml`

The fast configuration should establish a working end-to-end pipeline quickly.

The full configuration should enable deeper experimentation when resources permit.

---

## 6. Phase 1 — Dataset Discovery and Audit

Locate the actual competition files.

Search relevant repository directories, configured paths, and available local dataset locations.

Expected files:

```text
train.csv
test.csv
sample_submission.parquet
```

If files are missing and Kaggle CLI credentials are already configured, attempt a rule-compliant dataset download.

Never expose credentials.

Validate:

- Required columns.
- Data types.
- Missing values.
- Empty passages.
- Duplicate IDs.
- Exact duplicate texts.
- Near-duplicate passages.
- Invalid labels.
- Class frequencies.
- Number of unique prompts.
- Prompt-model coverage.
- Number of responses per prompt.
- Number of responses per model.
- Passage length statistics.
- Unicode and encoding integrity.
- Unexpected formatting.
- Potential label leakage.

Construct a prompt-model coverage matrix.

Determine whether the training set is a nearly complete factorial design of 150 prompts and 18 models.

Identify missing or repeated prompt-model combinations.

Inspect passages for explicit self-identification, model names, provider names, or other suspicious shortcuts.

Do not automatically remove such passages. Quantify their presence and investigate their impact through controlled experiments.

Save:

```text
reports/tables/dataset_summary.csv
reports/tables/class_distribution.csv
reports/tables/prompt_model_coverage.csv
reports/tables/data_quality_issues.csv
reports/tables/duplicate_analysis.csv
reports/dataset_audit.md
```

Execute the dataset audit notebook.

---

## 7. Phase 2 — Exploratory Data Analysis

Perform detailed linguistic and statistical exploration.

Investigate differences between authoring models and provider families.

Analyze:

- Word counts.
- Character counts.
- Sentence counts.
- Average sentence length.
- Sentence length variance.
- Average word length.
- Vocabulary diversity.
- Punctuation frequencies.
- Em dashes.
- En dashes.
- Hyphens.
- Colons.
- Semicolons.
- Parentheses.
- Quotation marks.
- Markdown headings.
- Bold and italic formatting.
- Bullet lists.
- Numbered lists.
- Newlines.
- Paragraph structure.
- Mathematical notation.
- Code formatting.
- Contractions.
- Pronouns.
- Transition words.
- Discourse markers.
- Repeated phrases.
- Common sentence openings.
- Common sentence endings.
- Function-word distributions.
- Character entropy.
- Word entropy.
- Readability.
- Lexical complexity.

Compare passages generated for identical prompts.

Quantify within-model variation and between-model variation.

Use effect sizes and appropriate statistical tests where informative. Apply multiple-testing corrections where conducting large numbers of significance tests.

Investigate whether features are associated with author identity after accounting for prompt and passage length.

Generate meaningful visualizations:

- Class distribution.
- Prompt-model coverage heatmap.
- Passage-length distributions.
- Punctuation fingerprints.
- Provider-level feature distributions.
- Stylometric correlation heatmap.
- Feature separability.
- PCA visualization.
- Optional UMAP visualization.

Treat embedding visualizations as exploratory, not proof of class separability.

Save all figures and underlying numerical tables.

Execute the EDA notebook and document observations.

---

## 8. Phase 3 — Leakage-Safe Validation

This is the most important experimental requirement.

Never use random row-level splitting as the primary validation methodology.

Use `prompt_id` as the grouping variable.

Create five deterministic folds using StratifiedGroupKFold or a verified equivalent.

For every fold:

- Training and validation prompt sets must be disjoint.
- Validate class coverage.
- Validate sample counts.
- Ensure every training sample receives exactly one out-of-fold prediction.
- Save fold assignments.
- Use identical fold assignments across model families.

Default random seed: 42.

Save:

```text
data/splits/grouped_folds.csv
reports/tables/fold_statistics.csv
reports/validation_report.md
```

All learned preprocessing must be fitted exclusively on the corresponding training fold.

This includes:

- TF-IDF vectorizers.
- Vocabulary selection.
- Feature scaling.
- Imputation.
- PCA.
- Feature selection.
- Calibration.
- Learned embedding transformations.

A frozen pretrained encoder may independently encode each passage before splitting if it has not been adapted to this dataset.

Do not fit supervised or dataset-adaptive transformations on validation data.

For tuning, use nested grouped validation where feasible or reserve a prompt-disjoint development holdout.

Distinguish model-selection cross-validation scores from independent confirmation scores.

Never present a score optimized on the same OOF predictions as an unbiased estimate of final generalization.

Add automated leakage tests.

---

## 9. Phase 4 — Baseline Models

Establish the following reference points:

### Baseline A

Uniform random classification.

Expected balanced accuracy: approximately 5.56%.

### Baseline B

Most-frequent-class classifier.

### Baseline C

Length-only classifier using:

- Word count.
- Character count.
- Sentence count.

This is a diagnostic baseline to identify potential length confounding, not the preferred final solution.

### Baseline D

Character TF-IDF with Logistic Regression.

### Baseline E

Character TF-IDF with Linear SVM.

### Baseline F

Word TF-IDF with Logistic Regression.

### Baseline G

Combined character and word TF-IDF.

Evaluate every feasible baseline using the same grouped folds.

Experiment with:

- Character n-grams from 2 to 6.
- Word unigrams, bigrams, and trigrams.
- Character-within-word n-grams.
- Sublinear term frequency.
- Minimum document frequency.
- Maximum vocabulary size.
- L1 and L2 regularization where appropriate.
- Regularization strength.
- Class-balanced weighting.

Preserve case and punctuation in character-level experiments.

Use sparse matrix representations and avoid unnecessary dense conversions.

Save fold metrics, OOF predictions, configurations, training durations, and fitted artifacts.

---

## 10. Phase 5 — Comprehensive Feature Engineering

Implement reusable feature extraction modules.

### A. Stylometric Features

Extract meaningful features from:

- Character statistics.
- Word statistics.
- Sentence statistics.
- Paragraph statistics.
- Punctuation.
- Formatting.
- Whitespace.
- Lexical diversity.
- Readability.
- Function words.
- Pronouns.
- Contractions.
- Discourse markers.
- Sentence opening patterns.
- Sentence ending patterns.
- Repetition.
- Entropy.
- Word-length distributions.
- Sentence-length distributions.
- Unicode character categories.

Use normalized frequencies where appropriate to reduce dependence on passage length.

### B. Syntactic Features

Where suitable offline resources are available:

- Part-of-speech distributions.
- POS n-grams.
- Grammatical patterns.
- Dependency statistics.
- Clause complexity.

Do not make the final notebook depend on online downloads.

### C. Lexical Features

Implement:

- Character TF-IDF.
- Word TF-IDF.
- Character-boundary n-grams.
- Function-word n-grams.
- Punctuation-only representations.
- Delexicalized text representations.
- Optional POS sequence representations.

### D. Topic-Suppressed Representations

Experiment with:

- Replacing content words with grammatical categories.
- Replacing numerical values with placeholders.
- Preserving punctuation and formatting.
- Function-word-only representations.
- Structural text representations.

Evaluate whether suppressing semantic information improves unseen-prompt generalization.

### E. Neural Embeddings

Where computationally feasible, extract embeddings using suitable publicly available pretrained encoders.

Candidate families:

- MiniLM.
- MPNet.
- RoBERTa.
- DeBERTa.
- ModernBERT.

Select models based on actual availability, licensing, memory requirements, and experimental value.

Cache embeddings and record model identifiers and versions.

### F. Language-Model Likelihood Features

As an optional advanced experiment, investigate whether small publicly available reference language models provide useful:

- Mean token negative log-likelihood.
- Perplexity.
- Token probability variance.
- Token entropy.
- Distributional surprisal features.

Only execute if computationally practical.

Do not assume these features identify the source model directly.

Validate every feature extractor against empty text, unusual Unicode, mathematical notation, and formatting edge cases.

Save a feature catalog describing each feature, its definition, and its expected purpose.

---

## 11. Phase 6 — Classical Machine Learning

Train and evaluate feasible models using the engineered features.

Candidate models:

- Logistic Regression.
- Linear SVM.
- Ridge Classifier.
- Complement Naive Bayes.
- Random Forest.
- Extra Trees.
- CatBoost.
- LightGBM.
- XGBoost.
- Regularized MLP.

Use appropriate model-feature combinations.

Do not blindly train every algorithm on every feature matrix.

For example:

- Sparse lexical features are suitable for linear classifiers.
- Dense stylometric features are suitable for tree ensembles.
- Frozen neural embeddings are suitable for regularized linear classifiers and lightweight MLPs.

Experiment with feature fusion:

- Stylometry only.
- Character TF-IDF only.
- Word TF-IDF only.
- Neural embeddings only.
- Stylometry plus lexical features.
- Stylometry plus neural embeddings.
- Combined representations.

Evaluate using grouped cross-validation.

Retain the strongest complementary models rather than simply the largest number of models.

Record failed experiments and their reasons.

---

## 12. Phase 7 — Deep Learning and Transformer Fine-Tuning

Implement a reproducible transformer-based sequence classification pipeline.

Use publicly available pretrained encoders.

Prefer lightweight architectures initially.

Candidate architectures:

- DistilRoBERTa.
- DeBERTa-v3-small.
- DeBERTa-v3-base.
- RoBERTa-base.
- ModernBERT-base.

Choose based on hardware and available checkpoints.

The classification head must predict 18 model classes.

Implement:

- Deterministic label encoding.
- Tokenization.
- Dynamic padding.
- Appropriate truncation.
- AdamW optimizer.
- Cross-entropy loss.
- Learning-rate scheduling.
- Warmup.
- Weight decay.
- Gradient clipping.
- Early stopping.
- Mixed precision where supported.
- Gradient accumulation.
- Best-checkpoint selection.
- Validation balanced accuracy.
- Macro F1.
- Per-class recall.

Suggested initial search space:

- Learning rate: 1e-5 to 5e-5.
- Epochs: 2 to 6.
- Effective batch size: 8 to 32.
- Maximum sequence length: 256 or 512, selected after tokenizer-length analysis.
- Weight decay: 0.01 to 0.1.
- Dropout: 0.1 to 0.3.

Start with a short pilot run to validate the implementation and estimate runtime.

If the pilot is stable and promising, execute grouped cross-validation within the resource budget.

Avoid training transformers from scratch.

If fine-tuning fails because of resource limitations, use frozen embeddings and document the limitation.

Save:

- Training histories.
- Loss curves.
- Validation curves.
- Checkpoints.
- OOF predictions.
- Tokenizer configuration.
- Model configuration.
- Resource usage.

---

## 13. Phase 8 — Advanced Research Architectures

Implement and evaluate advanced approaches only after establishing valid baselines.

### Experiment A — Hierarchical Classification

Train a provider-level classifier and model-level classifiers.

Provider families:

- OpenAI.
- Google.
- Anthropic.
- Qwen.
- ZAI.
- Moonshot AI.

Evaluate both hard routing and soft probabilistic routing where feasible.

For soft routing:

`P(model | text) = P(provider | text) × P(model | provider, text)`

Compare against direct 18-class classification.

### Experiment B — Multitask Learning

Implement a shared encoder with:

- An 18-class model prediction head.
- A six-class provider prediction head.

Use:

`total_loss = model_loss + lambda * provider_loss`

Evaluate several reasonable values of lambda.

Determine whether auxiliary provider supervision improves exact-model attribution.

### Experiment C — Supervised Contrastive Learning

Investigate whether embeddings can be trained to:

- Bring passages from the same authoring model closer.
- Separate passages from different authoring models.
- Preserve author information across different prompts.

Construct positive pairs from the same model across different prompts.

Include difficult negative pairs from different models answering the same prompt.

Never construct training pairs using validation samples.

Evaluate embeddings with a downstream classifier.

### Experiment D — Prompt-Invariant Learning

Investigate feasible approaches such as:

- Same-prompt hard-negative training.
- Topic-suppressed features.
- Adversarial prompt representation learning.
- Prompt-group-aware sampling.
- Semantic versus stylistic representation separation.

Treat these as experimental hypotheses.

Do not claim novelty or improvement unless supported by measured results.

If advanced experiments exceed available resources, prioritize the most promising architecture and document skipped alternatives.

---

## 14. Phase 9 — Hyperparameter Optimization

Optimize promising model families.

Use a staged approach:

1. Small initial search.
2. Identify promising configurations.
3. Expand search only where justified.
4. Confirm results using prompt-disjoint validation.

Use Optuna, randomized search, or efficient manual search as appropriate.

Avoid excessive search over the small dataset.

Optimize:

- TF-IDF parameters.
- Linear model regularization.
- Tree ensemble depth.
- Learning rate.
- Number of estimators.
- Feature subset selection.
- Neural classifier dropout.
- Transformer learning rate.
- Contrastive loss weighting.
- Multitask loss weighting.

Use balanced accuracy as the optimization objective.

Do not tune on hidden test predictions or public leaderboard feedback.

Use nested grouped validation or an independent grouped confirmation split for selected configurations when practical.

Record all trials.

---

## 15. Phase 10 — Probability Calibration and Ensembling

Build an ensemble using the strongest complementary models.

Candidate components:

- Character TF-IDF classifier.
- Word TF-IDF classifier.
- Stylometric CatBoost or LightGBM.
- Frozen embedding classifier.
- Fine-tuned transformer.
- Hierarchical or multitask model.
- Contrastive representation classifier.

Ensure every component uses the same deterministic class ordering.

Generate OOF probability matrices of shape:

`number_of_training_samples × 18`

For models that do not produce probabilities directly, implement suitable fold-safe calibration.

Never calibrate a model on the same examples used to fit it without an appropriate internal validation strategy.

Evaluate:

- Uniform probability averaging.
- Weighted probability averaging.
- Rank averaging.
- Regularized stacking.
- Provider-aware probability fusion.

Use only valid OOF predictions for ensemble development.

Optimize non-negative ensemble weights that sum to one.

Avoid overfitting ensemble weights to a small validation dataset.

Use cross-fitted stacking or independent grouped confirmation when feasible.

Report both:

- Ensemble-development OOF score.
- Independent or cross-fitted confirmation score.

Compare the ensemble against the strongest individual model.

If the ensemble does not improve reliable validation performance, retain the strongest individual model.

---

## 16. Phase 11 — Comprehensive Evaluation

For every completed model, calculate:

- Balanced accuracy.
- Ordinary accuracy.
- Macro precision.
- Macro recall.
- Macro F1.
- Weighted F1.
- Per-class precision.
- Per-class recall.
- Per-class F1.
- Provider-level accuracy.
- Top-3 accuracy where probabilities are available.
- Log loss where applicable.
- Calibration metrics where applicable.
- Fold mean.
- Fold standard deviation.
- Training duration.
- Inference duration.
- Model artifact size.

Use grouped bootstrap confidence intervals where feasible.

Bootstrap at the prompt level rather than treating all passages as independent.

Generate:

- Full 18-class confusion matrix.
- Provider-level confusion matrix.
- Normalized confusion matrices.
- Per-class recall comparison.
- Model comparison charts.
- Fold stability charts.
- Training curves.
- Calibration plots.
- Accuracy versus passage length.
- Accuracy versus confidence.
- Error distributions.
- Embedding visualizations.
- Feature importance plots.

Investigate:

- Most frequently confused model pairs.
- Within-provider versus cross-provider errors.
- Models with low recall.
- Performance on short passages.
- Performance on long passages.
- Formatting-sensitive predictions.
- High-confidence incorrect predictions.
- Prompt-level performance variation.

Save representative misclassified validation examples for qualitative analysis.

Do not report hidden test accuracy because hidden test labels are unavailable.

---

## 17. Phase 12 — Ablation and Robustness Studies

Perform controlled ablation experiments on the strongest practical model families.

Compare:

- Full features.
- No punctuation features.
- No formatting features.
- No explicit length features.
- Function words only.
- Character n-grams only.
- Word n-grams only.
- Stylometry only.
- Neural embeddings only.
- Without hierarchical supervision.
- Without contrastive learning.

Where appropriate, evaluate robustness under controlled text transformations:

- Whitespace normalization.
- Markdown removal.
- Case normalization.
- Punctuation removal.
- Length-controlled truncation.
- Number normalization.

Clearly distinguish original competition performance from transformed-text robustness experiments.

Investigate whether the model depends excessively on superficial formatting artifacts.

Do not use transformations that silently change the task definition.

---

## 18. Phase 13 — Final Model Selection

Select the final model or ensemble using:

1. Reliable grouped balanced accuracy.
2. Per-class recall.
3. Fold stability.
4. Independent confirmation performance where available.
5. Computational cost.
6. Kaggle offline compatibility.
7. Inference runtime.
8. Artifact size.

Do not automatically select the most complex model.

Retrain selected components on the full training dataset using the chosen configuration.

Alternatively, retain fold-trained models and average their predictions if validation supports this strategy.

Document the final selection rationale.

Save:

- Model checkpoints.
- Vectorizers.
- Feature extractors.
- Scalers.
- Label mappings.
- Calibration models.
- Ensemble weights.
- Configuration files.
- Dependency versions.
- Artifact checksums where useful.

Implement a unified inference interface.

Example:

```python
predict(text)
predict_proba(text)
predict_batch(texts)
```

The inference interface must support arbitrary batch sizes and preserve input ordering.

---

## 19. Phase 14 — Kaggle Submission Pipeline

Create a fully functional submission notebook:

```text
kaggle/submission.ipynb
```

The notebook must:

1. Discover the competition input path.
2. Load the actual test.csv.
3. Load training data if required.
4. Load all required local model artifacts.
5. Execute identical preprocessing.
6. Generate predictions in batches.
7. Decode predictions into valid model labels.
8. Construct the submission DataFrame.
9. Validate the submission.
10. Write `submission.parquet`.

Expected competition path:

```python
/kaggle/input/competitions/name-that-llm/test.csv
```

Validate:

- Correct column names.
- Correct number of rows.
- Unique IDs.
- Exact ID correspondence with test.csv.
- No null values.
- No invalid model names.
- Correct Parquet serialization.

Use:

```python
submission.to_parquet(
    "submission.parquet",
    index=False
)
```

The notebook must not depend on:

- Internet access.
- External API calls.
- Private credentials.
- Online model downloads.
- Absolute local Windows paths.
- Hidden test labels.

Package or document all required pretrained models and artifacts as appropriate Kaggle-compatible offline inputs.

If required artifacts have not been uploaded to Kaggle, clearly identify the necessary packaging and upload steps.

Test the notebook locally against the available interactive test file.

Additionally, perform a larger inference stress test using legitimate local validation passages to approximate the hidden test workload.

Measure runtime and memory.

Do not claim actual Kaggle compatibility unless the relevant environment has been tested.

Do not submit to Kaggle or publish notebooks automatically.

---

## 20. Phase 15 — Engineering and Automated Testing

Implement reusable source modules rather than keeping all logic exclusively inside notebooks.

Provide functional entry points for:

```bash
python scripts/audit.py
python scripts/create_folds.py
python scripts/train.py --config configs/experiments/smoke_fast.yaml
python scripts/evaluate.py
python scripts/predict.py --text "Example passage"
python scripts/submit.py
```

Adapt these interfaces to the existing architecture where appropriate.

Create automated tests for:

- Dataset schema.
- Label mapping.
- Provider mapping.
- Feature extraction.
- Empty text handling.
- Unicode handling.
- Fold leakage.
- OOF prediction coverage.
- Probability matrix shape.
- Probability normalization.
- Model serialization.
- Model deserialization.
- Inference consistency.
- Submission schema.
- Duplicate submission IDs.
- Invalid labels.

Run the test suite.

Fix failures caused by your implementation.

Do not suppress failing tests simply to produce a successful report.

---

## 21. Phase 16 — Experiment Tracking

Maintain a complete experiment registry.

For every experiment record:

- Experiment ID.
- Timestamp.
- Git commit.
- Configuration.
- Feature set.
- Model family.
- Random seed.
- Fold assignments.
- Fold scores.
- Mean balanced accuracy.
- Standard deviation.
- Macro F1.
- Per-class recall.
- Training duration.
- Inference duration.
- Artifact paths.
- Hardware information.
- Completion status.
- Failure reason if applicable.
- Notes.

Use CSV, JSON, MLflow, or an appropriate lightweight local tracking mechanism.

Save raw numerical results, not just plots.

Maintain:

```text
experiments/registry.csv
reports/experiment_log.md
reports/smoke_execution_manifest.json
```

Never overwrite previous experiment results without preserving their history.

---

## 22. Phase 17 — Research and Technical Reporting

Produce a comprehensive report describing the actual experiments.

Create:

```text
reports/smoke_final_report.md
reports/smoke_metrics.csv
reports/smoke_model_comparison.csv
reports/smoke_error_analysis.md
reports/smoke_ablation_results.csv
reports/smoke_resource_usage.json
research/smoke_research_findings.md
```

The final report must contain:

1. Executive summary.
2. Problem definition.
3. Dataset audit.
4. Exploratory analysis.
5. Validation methodology.
6. Feature engineering.
7. Baseline results.
8. Classical model results.
9. Transformer results.
10. Advanced architecture results.
11. Hyperparameter optimization.
12. Ensemble results.
13. Per-class performance.
14. Error analysis.
15. Ablation studies.
16. Robustness experiments.
17. Computational requirements.
18. Final architecture.
19. Kaggle submission readiness.
20. Research limitations.
21. Future improvement opportunities.

Clearly separate:

- Measured results.
- Observations.
- Hypotheses.
- Interpretations.
- Untested proposals.
- Failed experiments.
- Skipped experiments.

Do not invent citations or claim research novelty without a literature review.

---

## 23. Computational Budget and Adaptive Optimization

This is an autonomous experimental sprint, not an unlimited brute-force search.

Use the following priority order:

### Priority 0 — Mandatory

- Dataset audit.
- Grouped validation.
- Character TF-IDF baseline.
- Word TF-IDF baseline.
- Stylometric feature extraction.
- At least one dense-feature classifier.
- Valid OOF predictions.
- Final metrics.
- Working inference.
- Valid submission.parquet.

### Priority 1 — High Value

- Feature fusion.
- CatBoost or LightGBM.
- Frozen neural embeddings.
- Hyperparameter optimization.
- Probability calibration.
- Ensemble development.
- Error analysis.
- Kaggle notebook.

### Priority 2 — Advanced

- Transformer fine-tuning.
- Hierarchical classification.
- Multitask learning.
- Contrastive learning.
- Prompt-invariant learning.
- Likelihood-based features.
- Extensive ablation studies.

Complete Priority 0 before spending substantial resources on Priority 2.

Use pilot experiments to estimate training time.

Set explicit per-experiment budgets based on available hardware.

Stop unpromising experiments early where appropriate.

Avoid repeated expensive computation by caching deterministic intermediate artifacts.

Do not allow one optional failed experiment to prevent completion of the core pipeline.

Do not silently skip mandatory components.

---

## 24. Acceptance Criteria

The smoke branch is considered successfully completed only when the following core conditions are met:

- Actual dataset inspected.
- Dataset integrity documented.
- Prompt-disjoint validation folds created.
- At least one lexical baseline trained and evaluated.
- At least one stylometric classifier trained and evaluated.
- Multiple meaningful model comparisons completed.
- Actual balanced accuracy scores recorded.
- OOF predictions generated.
- Leakage checks passed.
- Best feasible model selected.
- Final model artifacts saved.
- Inference pipeline executed.
- Submission.parquet generated and validated.
- Kaggle notebook prepared.
- Automated tests executed.
- Final report generated.
- All development remains isolated on the smoke branch.

Advanced experiments are desirable but not mandatory if computational constraints prevent them.

Report incomplete criteria explicitly.

---

## 25. Final Response Format

At the end of execution, return a detailed summary using the following structure.

### A. Git Status

- Original branch.
- Current branch.
- Local commits created.
- Uncommitted changes.
- Confirmation that main/master was not merged into or modified by the experimental work.

### B. Dataset Findings

- Actual training sample count.
- Unique prompts.
- Class distribution.
- Missing values.
- Duplicates.
- Prompt coverage.
- Important observations.

### C. Model Leaderboard

Provide a table containing:

| Rank | Model | Feature Set | Grouped Balanced Accuracy | Fold Std | Macro F1 | Training Time | Status |
|---|---|---|---|---|---|---|---|

Use actual measured results only.

### D. Best Model

- Architecture.
- Hyperparameters.
- Validation score.
- Per-class performance.
- Model selection rationale.
- Independent confirmation score if available.

### E. Research Findings

- Most informative linguistic features.
- Most difficult model pairs.
- Provider-level versus exact-model attribution.
- Passage-length effects.
- Prompt generalization findings.
- Ablation results.

### F. Engineering Deliverables

- Source modules.
- Notebooks.
- Configurations.
- Tests.
- Model artifacts.
- Experiment registry.
- Inference pipeline.

### G. Submission Status

- Submission file path.
- Number of predictions.
- Schema validation.
- Offline dependencies.
- Estimated hidden-test runtime.
- Remaining Kaggle deployment steps.

### H. Blockers and Limitations

List every meaningful blocker, failed experiment, unverified assumption, and skipped component.

### I. Next Improvements

Rank the five most promising improvements based on measured experimental evidence.

### J. Final Verdict

State whether the branch is:

- Incomplete.
- Baseline-ready.
- End-to-end functional.
- Kaggle submission-ready.
- Experimentally competitive but not leaderboard-verified.

Do not declare leaderboard competitiveness without supporting evidence.

---

## 26. Final Instruction

Begin immediately.

Inspect the repository, create or safely switch to the `smoke` branch, and execute the entire feasible workflow.

Do not stop at generating a plan.

Do not stop after creating directories.

Do not stop after writing code.

Do not stop after the first successful model.

Execute the actual experiments, evaluate their results, optimize promising models, generate a valid submission, and document everything.

Use engineering judgment to balance model complexity, experimental rigor, available compute, and execution time.

The final deliverable must be a working, measurable, reproducible machine learning system rather than a theoretical proposal.

Proceed autonomously until all feasible phases have been completed.