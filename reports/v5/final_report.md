# LLMPrint V5 research report

## Evaluation summary

We reproduced V4 on all 2,699 official rows and verified 69 fitted-artifact and source files across the four release shards. The archived recipe gave 42.04% balanced accuracy and 41.39% macro F1. B scored 40.23% and 39.72%. The official folds contain all 18 models across 150 prompts and keep official prompt groups disjoint. The three-row CPU export reproduced the archived Kaggle output exactly. V4's verified public score is 0.401 (submission 59639863). [Reproduction](baseline_reproduction.md)

An alternate topic partition was constructed with a fixed, unlabeled lexical method. Full refits reached 38.23% for B and 39.00% for V4, paired interval -0.33 to +1.92 percentage points. Local evidence uses a repeatedly studied corpus. [Split results](independent_validation.md)

New external checks used the separately published CC BY 4.0 extended dataset. Rows with reconstructed official prompts, proxy aliases and unverifiable exact model IDs were excluded. Frozen samples contain 300 direct Anthropic passages across five labels and 240 direct OpenAI passages across four labels. Both samples cover 60 prompt groups. The external publisher supplies the route metadata. Ancestry screening used reconstructed official prompts and near-duplicate text checks, so it cannot rule out all undisclosed overlap. No 18-class independent cohort was admitted. [Provenance](external_data_audit.md)

| Locked conditional cohort | B | V4 | Paired 95% delta |
|---|---:|---:|---:|
| Claude, five classes | 43.33% | 44.00% | -2.67 to +4.33 pp |
| OpenAI, four classes | 36.25% | 36.25% | -4.17 to +3.76 pp |

## Fine-grained failures and ranking headroom

Gemini 3.7 and 3.8 Flash account for 95 reciprocal errors across five folds. GLM 5.3 and 5.3 Flash account for 61. Common OpenAI confusions include Terra to Luna (34) and Sol to Luna (31). Claude Fable 5 has 14.09% recall, and 68 errors cross provider boundaries. A specialist that only redistributes Claude mass has limited reach for those errors. [Directed confusion pairs](confusion_pairs.csv) [Per-class metrics](per_class_metrics.csv)

V4 correctly includes the true label in **62.53%**, **74.95%** and **89.59%** of class-balanced top-two, top-three and top-five candidate sets. Actual top-one accuracy is 42.05%. Knowing the correct provider but otherwise retaining V4 rankings yields 57.61% BA. Perfect specialists with V4's top-one label provider yield 73.83%. These are oracle ceilings on the original corpus. [Oracle table](oracle_analysis.csv)

Soft provider specialists increased confidence calibration on the original folds but reduced exact balanced accuracy to 40.38% (paired -2.96 to -0.40 pp). The individually selected pair classifiers increased it to 42.34%, correcting 62 errors and introducing 54. Their +0.30-point gain had an interval of -0.56 to +1.19 pp. The same correction gained 0.33 points on the alternate topics with an inconclusive interval. The learned cross-fitted top-two ranker corrected 39 and introduced 37 errors on the original folds, for 42.12% BA. It reached 39.04% in the topic environment. [Original ranking](candidate_ranking.csv) [Held-topic ranking](candidate_ranking_topic.csv)

Across fresh grouped seeds 103 and 271, full B refits reached 39.71% and 41.23% BA, and full V4 refits reached 41.49% and 41.93%. The paired interval versus B was +0.52 to +3.04 points for seed 103 and -0.45 to +1.89 points for seed 271. These are new split assignments on the same rows. [Seed 103](refit_grouped_103.csv) [Seed 271](refit_grouped_271.csv)

## Neural adaptation and training stability

The literature motivates comparing pretrained style encoders with exact-target adaptation. V5 tested compact DistilRoBERTa and the shipped LUSR backbone, with fixed model revisions and local-only Transformers inference. DistilRoBERTa's frozen linear head reached 32.97% on all five folds, versus 36.30% for frozen LUSR and 31.75% for LUAR. DistilRoBERTa's frozen MLP reached 31.71% and hit its 100-iteration convergence limit. [Literature and checkpoints](../../research/v5/literature_review.md) [Frozen comparison](encoder_comparison.csv)

| Neural pilot, historical outer fold 0 | Exact BA | V4 plus fixed 20% neural |
|---|---:|---:|
| Same-row V4 | 40.74% | 40.74% |
| DistilRoBERTa trained frozen head | 20.19% | 40.19% |
| DistilRoBERTa rank-8 LoRA | 27.04% | 41.85% |
| DistilRoBERTa final-layer unfreeze | 29.81% | 41.48% |
| LUSR LoRA, ordinary CE | 28.15% | 41.30% |
| LUSR LoRA, paired CE control | 26.85% | 40.93% |
| LUSR LoRA, paired CE and provider | 27.04% | 41.11% |
| LUSR LoRA, paired CE and contrastive | 26.48% | 40.93% |
| LUSR LoRA, both auxiliary losses | 26.85% | 40.93% |

All 20% neural blends had paired intervals spanning zero. None qualified to expand from the initial one-fold screening. Prompt probe accuracy on unseen authors but known prompts fell from 32.67% for frozen LUSR to 20.00% for both adapted paired arms, while exact attribution remained weak and the topic probe changed little. This comparison supports neither a generic claim of content invariance nor a deployment gain from the contrastive term. [Neural comparisons](neural_ablation_results.csv) [Representation geometry](representation_geometry.csv)

On the 18-example sanity check, the default mixed-precision scale produced early nonfinite gradient norms. Reducing the scale to 1024 eliminated skipped updates and restored 100% training recall after six epochs. Outer-fold pilots used fixed three-epoch budgets and restored the best inner grouped checkpoint. DistilRoBERTa LoRA trained 89,106 parameters and used about 467 MiB peak allocated GPU memory. The largest measured LUSR objective allocated about 633 MiB. Wall times include loading and evaluation inside the logged training loop. The machine has an RTX 3050 Laptop GPU with 4 GiB VRAM and 15.7 GiB visible system RAM. [Training curves and counters](training_metrics.csv) [Runtime](runtime_benchmarks.csv)

Frozen LUSR middle-layer mean pooling scored 38.34%, compared with 36.38% for last-layer mean and 33.67% for last-layer CLS under the same extractor and linear protocol. The middle-layer head had worse log loss, and this exploratory comparison arrived too late for candidate selection. The slight difference between the cached last-layer reference and the repeat uses a different mixed-precision extraction path. [Pooling comparison](pooling_comparison.csv)

## Source adaptation and content effects

On the locked Claude source, the prior screened external training set gave a 49.00% conditional BA standalone lexical specialist, versus 31.33% for official-only training. Equal-row pooling yielded 48.00%, while source-balanced pooling yielded 41.33%. This comparison measures direct source transfer among five labels. The official and screened training sets were distinguishable at 61.68% BA using raw text and 61.88% with punctuation removed. Punctuation alone reached 53.34% source BA. Removing punctuation from the evaluation text collapsed the fixed specialist from 41.33% to 22.00%. Masking digits left BA unchanged, using only the first 40 words yielded 31.00%, and removing the opening sentence yielded 40.00%. These are controlled stress tests. No invariance training was promoted based on them. [Source adaptation](adaptation_results.csv) [Source probe](source_probe.csv) [Content perturbations](content_sensitivity.csv)

## Leading V5 candidate

Train a 64-hidden-unit GELU specialist on pooled, frozen LUSR embeddings from official Claude passages and 5,000 screened older-source passages. Reuse the original V4 prediction and its LUSR pass. Blend 30% of the specialist conditional distribution into V4 within Claude only. The candidate preserves V4's provider mass and all non-Claude probabilities. Its frozen head stores standardization and fitted weights in a 211,900-byte NPZ and uses NumPy/SciPy inference. The exported head matched Torch probabilities to within 2e-6.

| Same-row evaluation | V4 | Pooled specialist plus V4 | Paired 95% delta |
|---|---:|---:|---:|
| Original grouped, 18 classes | 42.04% | 42.97% | +0.22 to +1.71 pp |
| Alternate topics, 18 classes | 39.00% | 39.56% | approximately 0.00 to +1.15 pp |
| Fresh grouped seed 103, 18 classes | 41.49% | 42.30% | +0.19 to +1.52 pp |
| Fresh grouped seed 271, 18 classes | 41.93% | 42.63% | approximately 0.00 to +1.37 pp |
| Locked external Claude, conditional five classes, GPU | 44.33% | 50.67% | +2.99 to +10.33 pp |

The topic and seed-271 lower endpoints do not establish a positive paired gain by themselves. Across all four evaluated environments and their word-length strata, the worst point estimate change was -0.27 points. The 50.67% external result is conditional on the five Claude classes, against same-device V4; it does not reach the overall 0.500 Kaggle milestone. Official grouped macro F1 rose from 41.39% to 42.24%. Log loss fell from 1.754 to 1.735 and ECE increased from 0.1325 to 0.1380. Pooled standalone Claude classification was weaker than V4's within-Claude ranking on the official folds (53.65% versus 56.31%), while the soft mixture recovered complementary errors in the full taxonomy. [Original adaptation](neural_adaptation_results.csv) [Topic adaptation](neural_adaptation_results_topic.csv) [Conditional check](candidate_external_claude.json)

## Local deployment verification

The candidate reuses the V4 tokenizers and encoders with no network access or runtime fitting. The local RTX 3050 runs validated 3, 100, 1,000, 4,000 and 6,000 rows in 17.81, 19.98, 41.91, 87.62 and 120.44 seconds respectively. Peak RSS was 2.23 GiB and peak allocated VRAM was 462 MiB. The CPU notebook and GPU rehearsal agreed on all three official example labels. Reordering and singleton inference changed probabilities by at most 2.10e-7. This tests deployment invariance on the example, not hidden-data accuracy. The current 25-test suite passed.

- [Production notebook](../../kaggle/submission_v5_pooled_claude.ipynb)
- [Diagnostic notebook](../../kaggle/debug_v5_pooled_claude.ipynb)
- [Inference timings](runtime_benchmarks.csv)
- [Batch invariance evidence](candidate_invariance.json)


## Remaining research limitations

The official corpus is repeatedly reused. The held-out source has only conditional coverage and its routes are publisher-attested. The pilot's learned encoders were screened on one untouched outer fold with inner grouped checkpoint selection. The full B and V4 relaunches used fixed recipes, and the more expensive full nested B/V4 refit grid was not run. Content perturbations were evaluated at inference without carrying out an augmentation-training sweep. No full transformer fine-tuning or unreviewed remote checkpoint code was used.

Explore fold-local middle-layer LUSR pooling and a more diverse exact-version cohort for Gemini Flash and GPT-5.6 siblings. Freeze the next candidate and evaluation split before reusing the external labels. Retain the paired-sampler control in any further contrastive experiment so changes in prompt decodability can be attributed to the loss rather than sampling.

## Kaggle deployment outcome

Kaggle verified the private V5 artifact dataset version 1 against its SHA-256 manifest. Both pinned CPU notebooks completed. The ordinary diagnostic validated 100 passages in **64.21 seconds**, and the production example Parquet matched the local GPU results on all three ordered IDs. The production notebook is ready for a competition submission.

Kaggle reported **zero competition submissions remaining** after the notebooks completed on December 11 IST. No V5 competition submission was made and there is no V5 public score. V4 remains the champion at **0.401**. The Kaggle milestones of 0.500 and 0.600 remain open. The exact dataset, notebook versions, output checksum and quota reading are in the execution manifest.

- [Verified private artifact dataset](https://www.kaggle.com/datasets/fad1928/llmprint-v5-pooled-claude)
- [Production notebook](https://www.kaggle.com/code/fad1928/llmprint-v5-pooled-claude-cpu)
- [Diagnostic notebook](https://www.kaggle.com/code/fad1928/llmprint-v5-pooled-claude-diagnostic)
- [Kaggle submission history](https://www.kaggle.com/competitions/name-that-llm/submissions)
- [Execution manifest](execution_manifest.json)
- [Candidate robustness across environments](candidate_robustness.csv)
