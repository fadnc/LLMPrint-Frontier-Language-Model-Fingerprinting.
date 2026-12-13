# V10 status report — V9 score and audited multi-source data pilot

**Date:** 2026-12-13
**Branch:** `research/v10-multisource-data`
**V9 result commit:** `edd6f27`
**Scope:** V9 score review and one controlled, prompt-grouped external-data screening experiment. This is not a V10 neural model or deployment.

## Current competition result

Authenticated Kaggle submission history returned:

| Candidate | Submission | Public balanced accuracy | Status |
|---|---:|---:|---|
| V9-C: V7 + ATLAS + ModernBERT + DeBERTa | 59795450 | **0.605** | Current best |
| V9-A: V7 + ATLAS | 59774444 | 0.587 | Completed |
| V7 Qwen | 59707527 | 0.586 | Preserved rollback |

V9-C is +0.019 over V7 and +0.018 over V9-A. These are hidden-test competition scores, not internal CV estimates. They show that the submitted V9-C recipe surpassed the prior score; they do not identify which added reader caused the gain. V9-B was not submitted. There is no verified V7-aligned OOF matrix, so component attribution and supervised fusion remain unresolved. Kaggle CLI did not return the full competition execution duration; V9's three-row smoke run (352.85 seconds) is not a full-size runtime measurement.

The 0.700 aspirational target was not reached. The best verified score is 0.605. Do not infer that a one-day jump to 0.700 is feasible from these results.

## V10-D01: Does the audited multi-source pool help?

### Data and protocol

The experiment used the official 2,699-row, 18-class training file and the audited V6 source-balanced export of 4,533 Tier A records. The external pool contains records from three source datasets: Kaan Claude API generations, LXDLX synthetic generations, and the Prvsiyan extended dataset. It covers only eight competition labels, while ten labels have no admitted external records. Checksums matched the audited inputs:

| Input | Rows | SHA-256 |
|---|---:|---|
| Official training | 2,699 | `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707` |
| Strict Tier A corpus | 21,386 | `b1ff51cda598e6487bffdf0a50d0496952d1134c69532021a192d866e9b4612f` |
| Source-balanced subset used | 4,533 | `33098fc90ef671a9d6a44612fb5f349ac6c9b68b6ce01e72c60fa4c21118eb04` |

We compared official-only training against official plus the source-balanced multi-source sample. Both used the same five shuffled `StratifiedGroupKFold` folds (seed 42), grouped by official `prompt_id`; every fold had all 18 classes and no prompt overlap. Character and word TF-IDF vectorizers and the logistic classifier were refit inside each fold. External sample weights were normalized per covered class to the corresponding official training class mass. The evaluation is repeated use of the official corpus, not an independent test.

### Results

| Condition | Full OOF BA | Macro F1 | Top-3 balanced recall | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Official only | 0.3122 | 0.2957 | 0.6353 | 2.5439 | 0.8982 | 0.2192 |
| Official + source-balanced external | 0.2571 | 0.1857 | 0.4492 | 2.5377 | 0.8921 | 0.1322 |

Paired prompt-bootstrap change in BA (external condition minus official-only): **-0.0552**, 95% interval **[-0.0710, -0.0391]** (1,000 resamples, seed 24301). Fold BA was 0.2926–0.3298 for official-only and 0.2259–0.2784 with external data.

External data improved some covered classes, including Claude Sonnet 5 (+0.280 recall), Claude Opus 4.6 (+0.247), Gemini 3.8 Flash (+0.260), and Gemini 3.6 Flash (+0.180). Several uncovered classes declined sharply: Gemini 3.7 Flash (-0.433), GPT-6 Astra (-0.347), Kimi K3 (-0.280), GPT-5.5 (-0.280), and GPT-5.6 Luna (-0.267). These class-wise movements are consistent with a coverage/domain imbalance concern, but do not by themselves establish the causal mechanism.

### Interpretation and limits

For this sparse full-taxonomy classifier and this fixed external weighting recipe, multi-source pooling reduced balanced accuracy. It should **not** be added to V9 on this evidence. It does not prove that external data cannot help a fold-trained neural specialist restricted to covered Claude/Gemini classes, and it is not an experiment on the V9 model or its public score. The only evaluated external condition was the 4,533-row source-balanced export; single-source conditions and the full 21,386-row pool were deferred after the full-source pilot implied substantially higher CPU cost. The logistic-regression `liblinear` multiclass deprecation warning did not stop execution; the solver should be modernized before future runs.

The V6 audit found 21,386 admitted Tier A passages across eight labels and 6,223 screened prompt ancestries; it separately quarantined or retained duplicate citations for 470,154 rows. The external set is not 21,386 new, uniformly distributed examples. It is Claude-heavy, has only 381 Gemini records total, and lacks coverage for ten official labels. The screenshot's 556.85 GB describes attached inputs (including large model artifacts), not 556.85 GB of independent labeled passages.

## Research context

Public evidence supports evaluating fingerprints across sources and domains but does not imply that pooling automatically improves accuracy. McGovern et al. study model fingerprints across domains and report that attribution signals can persist under some shifts ([ACL Anthology, 2025](https://aclanthology.org/2025.genaidetect-1.6/)). An external competition write-up reports a Qwen3-8B pipeline on 38,935 passages with 0.615 grouped OOF and 0.663 public score, but this is author-reported and does not isolate the effect of adding datasets ([Nihal Sulaiman project page](https://nihalsulaiman.com/projects/name-that-llm/)). These results motivate a controlled adaptation study, not a claim that dataset count raises accuracy.

## Recommended next step

Retain V9-C as the measured leader and V7 as rollback. Do not submit the current sparse data-pooling experiment. If continuing V10, the highest-value next test is a prompt-grouped, fold-local specialist experiment on the five covered Claude labels and the three covered Gemini labels, with source held out where the row counts permit. Evaluate conditional performance first, preserve provider probability mass in any full-taxonomy fusion, and only run that fusion with valid aligned predictions. A new V9/V10 score should be pursued only after actual inference and submission validation; no public-score weight search is justified.

## Reproducibility

- Script: `scripts/v10/run_multisource_data_ablation.py`
- Configuration: `configs/v10/data_ablation.yaml`
- Protocol: `research/v10/data_scaling_design.md`
- OOF predictions: `artifacts/v10/data_ablation/` (generated, ignored by Git)
- Tables: `reports/v10/data_ablation_results.csv`, `data_ablation_folds.csv`, `data_ablation_per_class.csv`
- Detailed manifest: `reports/v10/data_ablation_manifest.json`
- Script lint: `ruff check scripts/v10/run_multisource_data_ablation.py` passed.
