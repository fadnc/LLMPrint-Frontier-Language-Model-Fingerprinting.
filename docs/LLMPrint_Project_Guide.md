# LLMPrint
## Project and architecture guide

**Frontier language model fingerprinting · Research, models, and deployment**

**Release covered:** V4 · December 10, 2026

LLMPrint predicts which of 18 language models wrote an unlabeled passage. It was built for Kaggle's **Name That LLM** competition and investigates whether authoring models leave linguistic signals that hold up across prompts, topics, and data sources.

**Current production release:** V4 scored **0.401** public balanced accuracy on Kaggle, compared with **0.398** for V2.2 B and **0.348** for V1. Its Kaggle submission ID is **59639863**. The project target of 0.600 remains open.

| Component | What it does |
|---|---|
| Data and validation | Cleanly separates prompts between training and validation, then tests sensitivity to topic, length, and batch composition. |
| Lexical attribution | Learns signals from character and word fragments and from measurable writing habits. |
| Neural attribution | Converts each passage into style-oriented vectors using frozen LUSR and LUAR encoders. |
| Claude specialist | Refines the relative probabilities of five Claude models using screened external examples. |
| Kaggle deployment | Runs a pinned offline notebook and emits a validated two-column Parquet submission. |

### End-to-end workflow

```text
Official training passages → dataset audit → prompt-grouped folds
  → fold-local features and model heads → out-of-fold predictions
  → robustness tests → offline, versioned release artifacts

Official test passages → CPU or GPU inference → 18-class probabilities
  → one model label per ID → submission.parquet → Kaggle scoring
```

Training and inference share Python modules and the fixed class taxonomy. The production notebook loads fitted artifacts and pretrained weights. The research code trains classifiers and compares releases locally.

[Competition](https://www.kaggle.com/competitions/name-that-llm) · [V4 final report](../reports/v4/final_report.md) · [Deployment record](../reports/kaggle/deployment_report.md)

## Data and evaluation

The official training file has **2,699 passages** from **150 prompt groups**. In 149 groups, all 18 models are represented. One group lacks Claude Fable 5. Passage length ranges from **36 to 274 words**, with a median of **101**. The official duplicate audit found zero pairs above its character 4-gram cosine threshold of 0.90.

| Provider | Official model labels |
|---|---|
| OpenAI | gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra |
| Google | gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash |
| Anthropic | claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5 |
| ZAI | glm-5.3, glm-5.3-flash |
| Qwen | qwen3.8-max |
| Moonshot AI | kimi-k3 |

### Training, validation, and reporting

Training rows provide `id`, `prompt_id`, `text`, and `model`. The classifier reads passage text. IDs track rows and predictions. Prompt IDs define the folds, and model names supply the target labels. Original punctuation, whitespace, case, and Unicode remain available for feature extraction.

The historical protocol uses five shuffled `StratifiedGroupKFold` folds grouped by prompt ID with seed 42. Each learned transform fits on the training portion of the fold. Out-of-fold predictions preserve row IDs and the explicit probability column order. **Balanced accuracy** averages the recall of the evaluated classes equally. Reports also track macro F1, per-class confusion, provider and top-three accuracy, log loss, Brier score, and expected calibration error.

V4 added repeated and nested grouped probes, topic-held-out refits, simulated incomplete prompt groups, class imbalance, length strata, source holdouts, and changes in batch order and composition. Paired confidence intervals resample whole prompt groups. Full historical replay uses archived folds, and the original corpus has informed several rounds of model selection.

### External provenance

The community 13k corpus has a **CC BY 4.0** license and was screened for exact model identity and related prompts. The 24k Claude corpus is **CC0**. Screening excluded **3,857 official-prompt replays** and retained **19,910 eligible screened passages**. The deployed specialist uses a 5,000-passage subset. Raw external text is unnecessary for the Kaggle inference notebook.

[Official data](https://www.kaggle.com/competitions/name-that-llm/data) · [Dataset audit](../reports/v4/dataset_audit.md) · [Evaluation protocol](../research/v4/evaluation_protocol.md) · [Claude source audit](../reports/v3_1a/claude_source_audit.md)

## How the production model works

V4 starts from the verified V2.2 B probability vector for each passage, then adds two independent ways to refine it. The output is an 18-class probability distribution.

### Variant B base

1. **V1 lexical and stylometric fusion.** Character and word TF-IDF represent recurring text fragments. Numeric style features capture measurable patterns such as punctuation and passage structure. A logistic regression head converts the combined representation into model probabilities.
2. **V2 multiview lexical classifier.** A second sparse lexical predictor learns from complementary views of the same text. Each fitted vectorizer and classifier is versioned with the release.
3. **Frozen LUSR classifier.** A pretrained RoBERTa-based authorship encoder maps each passage into a 768-dimensional vector. A fitted classifier maps that vector to the 18 model labels.

B aligns the three probability vectors to the same class order and combines them with the release's geometric averaging recipe. The production path handles lexical matrices in sparse blocks and neural features in batches.

### Two V4 branches

| Branch | Computation |
|---|---|
| B plus LUAR | Run the frozen LUAR-MUD encoder on one passage per episode. Mask padding, mean-pool token representations, and project into a 512-dimensional embedding. A fitted head predicts the same 18 labels. Geometrically combine that distribution with B at 20% LUAR weight and normalize. |
| B plus Claude | Run a five-class specialist on the same passage. Use a 40% mix to redistribute B's total Claude probability among the five Claude labels. This branch preserves B's original Claude family probability and leaves other model probabilities as they were. |

V4 takes the **arithmetic mean** of those two branch outputs. It writes the label with the highest final probability for each ID. The averaging stage can change the overall Claude probability through the LUAR branch. Each prediction uses only that passage, so unrelated passages cannot alter its features or neighbor context.

```text
Passage → V1 lexical/stylometric + V2 multiview + frozen LUSR → B
   B + frozen LUAR head (20% geometric weight) → distribution P
   B + within-Claude specialist (40% mix)     → distribution Q
                 (P + Q) / 2 → argmax → predicted model
```

[V4 inference code](../src/llmprint/v4/production.py) · [LUSR model card](https://huggingface.co/rrivera1849/LUSR) · [LUAR-MUD model card](https://huggingface.co/rrivera1849/LUAR-MUD)

## How the architecture evolved

Local scores are balanced accuracy on the original five grouped folds. Public scores come from successful hidden-test reruns and represent a separate evaluation.

| Release | Architectural or deployment change | Local BA | Kaggle public |
|---|---|---:|---:|
| V1 | Character and word TF-IDF plus stylometry with a logistic head | 34.56% | 0.348 |
| V2 / V2.1 | Full lexical and neural stack with topic reranking. V2.1 attempted a deployment repair. | 46.60% for V2 | Hidden reruns failed |
| V2.2 A | V1 fusion plus the multiview lexical classifier | 37.38% | 0.359 |
| V2.2 B | A plus the frozen LUSR classifier | 40.23% | 0.398 |
| V2.2 C | B plus a prompt-aware contrastive LUSR head | 40.67% | 0.387 |
| V2.2 D | C plus soft topic-neighbor reranking | 46.60% | 0.374 |
| V2.2 E | B plus soft topic-neighbor reranking | 44.60% | 0.357 |
| V3 | B plus a head using raw and topic-centered LUSR embeddings | 44.82% | 0.371 |
| V3.1a | V3 plus the within-Claude specialist | 45.34% | 0.373 |
| **V4** | **Independent B, LUAR, and Claude-specialist ensemble** | **42.04%** | **0.401** |

### Batch-aware experiments and their tradeoffs

The contrastive head learns an embedding that brings same-model responses across prompts closer together and distinguishes different models responding to the same prompt. The soft reranker uses text similarity to adjust predictions based on other passages in the inference batch. V3 moves the neighbor information into the features by subtracting a weighted neighbor centroid from the LUSR vector and joining the residual with the raw embedding.

D's local lead over B fell from **6.37 percentage points** on complete groups to **0.12** at 25% group coverage. V3 and V3.1a fell to about **25.5%** when scoring passages individually. These experiments demonstrate batch sensitivity. Kaggle's actual hidden prompt composition and the cause of its performance differences remain unknown.

V4 evaluated lexical and statistical features, POS sequences, discourse markers, tree models, provider routing, frozen encoders, reference-model likelihoods, and nested ensembles. The deployed LUAR/Claude combination had the strongest measured robust result among these candidates. It improved topic-held-out balanced accuracy by **1.81 points** over freshly refitted B. The improvement on Kaggle was **0.003**.

[V2.2 engineering report](../reports/v2_2/final_report.md) · [V4 findings and ablations](../reports/v4/final_report.md) · [Fingerprint atlas](../research/v4/fingerprint_atlas.md)

## Engineering and release infrastructure

### Workspace and toolchain

| Path | Responsibility |
|---|---|
| `src/llmprint/` | Shared data contracts, taxonomy, feature extraction, training, inference, and evaluation. V4 inference lives in `src/llmprint/v4/`. |
| `configs/` | Split seeds, features, experiment recipes, and deployment options. |
| `scripts/` | Data audits, experiment runners, artifact builds, benchmarks, and Kaggle automation. |
| `notebooks/`, `research/` | Research analyses, methodology, hypotheses, and experiment journals. |
| `data/`, `artifacts/` | Local datasets, model weights, caches, builds, and predictions. Large files are generally kept outside Git. |
| `kaggle/`, `reports/`, `tests/` | Notebook entry points, evidence and deployment state, and automated project tests. |

The local research workspace uses Windows 11, an Intel Core i5-12450H, about 16 GB RAM, and an RTX 3050 Laptop GPU with 4 GiB VRAM. NumPy, SciPy, pandas and scikit-learn handle data and classical models. PyTorch and Transformers run the frozen encoders. Safetensors stores neural weights, Joblib stores fitted classical models, and PyArrow reads and writes Parquet.

### Offline build and deploy

1. **Build the artifacts.** Package fitted classifiers for the appropriate scikit-learn slots, including **1.6.1** and **1.7.1**, and include source, tokenizer files, configurations, and checkpoint weights where required.
2. **Verify and mount.** The private V4 notebook mounts the official competition data and four pinned private version-1 datasets: lexical, neural, V4 independent, and the fitted Claude specialist. It uses explicit mounts and SHA-256 checks to verify the expected files and versions.
3. **Run the notebook.** The notebook logs the release and runtime environment, reads the mounted official test CSV dynamically, and runs without network access or runtime fitting. The mounted data stays read-only. The notebook writes to `/kaggle/working`.
4. **Validate output.** Write `submission.parquet` with exactly `id` and `model`. Check row count, exact ID correspondence and uniqueness, official labels, and successful Parquet readback.
5. **Submit and monitor.** The official Kaggle CLI submits the completed production notebook version. The local automation checks quota, monitors the submission ID, and stores versions, checksums, and scores in `reports/kaggle/deployment_state.json`. The ordinary diagnostic notebook is run separately.

The original V2 and V2.1 notebooks passed their small example runs but failed hidden scoring. V2.2 introduced artifact verification, pinned dependency slots, stage profiling, bounded matrix processing, and incremental rollout. The actual V2 and V2.1 hidden-test exceptions remain unresolved.

[Automation and resume commands](KAGGLE_AUTOMATION.md) · [V4 execution manifest](../reports/v4/execution_manifest.json) · [Kaggle diagnostic notebook](https://www.kaggle.com/code/fad1928/llmprint-v4-independent-diagnostic)

## Verification and reproducibility

### Verified V4 measurements

| Environment | Passages | Wall time | Result |
|---|---:|---:|---|
| Local GPU rehearsal | 4,000 | 94.78 s | Validated all rows |
| Local GPU rehearsal | 6,000 | 104.36 s | Validated all rows |
| Local CPU rehearsal | 4,000 | 34 min 37 s | Matched every GPU label for identical IDs |
| Private Kaggle CPU diagnostic | 100 | 55.67 s | Validated all rows |
| Kaggle hidden scoring, CPU | Hidden | — | Public score 0.401, submission 59639863 |

Peak local GPU rehearsal process memory was **2.22 GiB**, with approximately **313 MiB** peak allocated VRAM. The 4,000-row local CPU rehearsal peaked at **1.48 GiB** process RAM. The 6,000-row CPU rehearsal was stopped after verifying the GPU run and obtaining a successful Kaggle CPU score. The project test suite passed all **22 tests**.

### Working with the repository

Run the commands from the repository root after activating the project's Python environment. Install the optional modeling and deep-learning extras when reproducing those experiments, and use a CUDA-enabled PyTorch build for the GPU benchmark. Benchmark and Kaggle commands expect the pinned release artifacts to be present.

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/v4_benchmark.py gpu
python scripts/v4_benchmark.py cpu --full-size
python scripts/kaggle_deploy_v4.py --monitor-only
```

The monitor command reads an already recorded submission and checks its status through the official CLI. The authenticated Kaggle CLI configuration belongs outside the repository. The experiment registry, validation tables, and execution manifest document the data hashes, class order, selected recipe, and remote versions.

### Open research questions

The verified gain is modest. Closely related models within the same provider remain difficult to distinguish. A head-to-head B versus V4 test on an eligible independent source with unrelated prompts would strengthen the transfer evidence. The repeated and nested full-corpus estimates in V4 used a frozen LUSR probe. A complete historical refit across all redesigned splits remains open.

[Local benchmark evidence](../reports/v4/production_gpu_benchmark.csv) · [CPU benchmark](../reports/v4/production_cpu_scalability_benchmark.csv) · [Experiment registry](../reports/v4/experiment_registry.csv) · [Research journal](../research/v4/research_journal.md)
