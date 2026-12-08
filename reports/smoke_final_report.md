# LLMPrint smoke sprint

## Summary

The selected deployed model reached **34.56% pooled balanced accuracy** and **33.95% macro F1** across five held-out-prompt folds. The fold mean was 34.56% with a population standard deviation of 1.53 percentage points. The deployment is an offline CPU pipeline. A rank ensemble reached 35.56% on the same development folds and is a follow-up candidate.

The sprint predicts exact authoring model among 18 options. It uses the official competition data. [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)

## Data audit and exploratory analysis

The training file contains 2,699 passages, 150 prompts, and 18 classes. Each class has 150 examples except Claude Fable 5, which has 149. There is one absent prompt–model combination and no repeated combination. Required values and IDs passed schema checks. No exact duplicate texts or near duplicates at character 4-gram cosine ≥ 0.90 were found. Length ranged from 36 to 274 words, with a median of 101. The audit flagged 29 passages containing model or provider terms. Fused-model accuracy was 20.69% on flagged passages and 34.72% on other passages. The cohort is small, terms can be incidental, and the comparison is observational. [Audit](dataset_audit.md) · [Mention cohorts](tables/fused_model_mention_cohorts.csv)

The strongest measured prompt- and length-adjusted associations among the prespecified descriptive features were average word length (η² 0.431), em dash rate (0.406), and rough readability (0.355). Their Benjamini–Hochberg-adjusted permutation q values were approximately 0.003. The two-dimensional descriptive PCA explained 37.7% of selected feature variance. [EDA](stylometric_eda.md)

## Validation and features

All five shuffled stratified group folds used seed 42 and `prompt_id`. Each validation fold contains 30 distinct prompts and 539 or 540 passages. All classes appear in each training and validation fold. Held-out predictions cover the 2,699 rows exactly once. Each vocabulary and scaler fits within its training fold. SVM probabilities use internal prompt-grouped calibration with separate training and calibration examples. OOF tables preserve the explicit taxonomy order.

Character windows retain whitespace, punctuation, and case. Word tokens retain punctuation and case. The fused pipeline concatenates both sparse TF-IDF blocks with fold-standardized dense stylometry at weight 0.04. Sparse vocabularies cap at 60,000 character and 55,000 word features, with minimum document frequency 2 and sublinear term frequency. Character n-grams span 3–5 characters, word n-grams span 1–2 tokens, and the class-balanced one-vs-rest logistic classifier uses L2 regularization and C=4. Full-data refitting preserved these settings. [Fold statistics](tables/fold_statistics.csv) · [Selected model class metrics](tables/fused_classification.csv)

## Measured comparisons

| Experiment | Grouped balanced accuracy | Macro F1 |
|---|---:|---:|
| Rank ensemble, exploratory | 35.56% | 35.11% |
| Character + word TF-IDF + stylometry | 34.56% | 33.95% |
| Character + word TF-IDF | 34.08% | 33.35% |
| Equal lexical ensemble, exploratory | 34.08% | 32.94% |
| Word unigrams through trigrams | 32.23% | 31.41% |
| Word unigrams and bigrams | 32.19% | 31.37% |
| Character TF-IDF | 31.86% | 31.31% |
| Calibrated character SVM | 31.60% | 30.03% |
| Stylometric CatBoost | 30.52% | 29.28% |
| Content-suppressed character structure | 29.23% | 29.06% |
| Stronger-regularized stylometric logistic | 27.08% | 27.16% |
| Stylometric Extra Trees | 26.82% | 25.19% |
| Frozen MiniLM + stylometry | 26.71% | 26.92% |
| Stylometric logistic | 23.26% | 23.30% |
| Soft provider hierarchy, stylometry | 22.41% | 22.26% |
| Frozen MiniLM | 13.49% | 13.46% |
| Length only | 11.89% | 9.26% |
| Uniform random | 5.85% | 5.85% |
| Majority | 5.53% | 1.05% |

The full comparison includes model size, compute time, provider accuracy, top-3 accuracy, probability metrics, and prompt-bootstrap intervals. [Model comparison](smoke_model_comparison.csv)

Nested three-way grouped tuning inside each outer fold evaluated word C values of 0.5, 4, and 12. The resulting word selection procedure confirmed at 31.97% balanced accuracy across the five outer folds. The selected fusion has no separate confirmation estimate. The two-epoch MiniLM fine-tuning pilot selected a checkpoint on inner prompts and scored 5.37% on a single outer fold. Its training budget was 30 prompts. The result applies to that pilot setting. [Nested search](tables/nested_word_trials.csv) · [Transformer pilot](smoke_transformer_pilot.json)

The character, word, stylometric logistic, and CatBoost rank ensemble had the highest exploratory balanced accuracy. Its advantage over fusion was 1.00 percentage point, with a paired prompt-bootstrap interval of −0.37 to +2.41 points. Equal probability averaging of those components reached 30.71%, and OOF-fitted weights optimized for class-balanced log loss reached 31.41%. The weighting objective targeted probability quality, and its accuracy remains a development result. We retained the fused classifier for its simplicity, strong class-level performance, and verified offline package. The post-hoc rank result warrants confirmation under a prespecified comparison. [Ensemble weights](tables/ensemble_weights.csv) · [Paired grouped interval](tables/smoke_verification.json)

## Errors, ablations, and robustness

Provider accuracy was 67.88%, compared with 34.57% ordinary exact-model accuracy. Gemini 3.7 Flash and 3.8 Flash were the dominant confusion pair, accounting for 95 errors across both directions. Gemini 3.1 Pro Preview recall was 70.67% and Claude Fable 5 recall was 12.08%. Exact accuracy increased from 27.37% for at most 75 words to 43.00% for over 175 words. Passage regime, vocabulary, and format may all influence that association. [Error analysis](smoke_error_analysis.md) · [Length bands](tables/best_by_length_band.csv)

Removing explicit length features from stylometric logistic reduced balanced accuracy by 0.63 percentage points, removing the formatting block by 0.48 points, and removing the explicit punctuation block by 3.74 points. Correlated features can still convey these properties. For fused-model validation passages, punctuation removal reduced balanced accuracy to 14.78%, truncation to 75 words reduced it to 30.15%, and case folding reduced it to 33.52%. Whitespace normalization left the aggregate score at 34.56%. The original-text OOF score remains the competition estimate. [Ablations](smoke_ablation_results.csv) · [Robustness](smoke_robustness_results.csv)

## Offline artifact and limitations

On Windows 11 with Python 3.12, local batch inference over 4,000 passages took 11.92 seconds plus 1.05 seconds for artifact load. The inference process peaked at 349 MiB RSS, and the trusted model bundle is 15.64 MiB. The benchmark cycles through official training passages to match the estimated workload. It measures inference throughput only. GPU inspection found a 4 GiB RTX 3050 Laptop GPU with working CUDA in PyTorch. [Resource record](smoke_resource_usage.json)

The local CLI and executed notebook both round-trip validated the three interactive test rows. The private offline ZIP includes the fitted bundle, source, and dependency versions. Kaggle upload, execution in Kaggle’s scoring image, and leaderboard scoring remain unverified. Three automated tests passed. [Reproduction](../docs/smoke.md) · [Submission notebook](../kaggle/submission.ipynb)

The sprint leaves topic-cluster holdouts, eligible cross-source experiments, POS and dependency models, likelihood features, broader transformer CV, multitask training, contrastive training, hard hierarchy, and independently confirmed stacking unmeasured. The immediate follow-ups are confirming the rank ensemble on an independent prompt or topic split, improving attribution under punctuation shift, targeting short passages, analyzing the Gemini Flash and Claude Fable errors, and checking whether a stronger encoder improves over the lightweight neural pilots.
