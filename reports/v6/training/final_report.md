# LLMPrint V6 multi-layer fingerprinting

## Official development results

V5 reproduced from the pinned artifact chain. V6 uses independent passage inference, applying specialist probabilities only within their covered classes. The best measured conditional combination uses a 64-unit GELU Claude head over pooled LUSR layers 6 and 12 plus a regularized Gemini 3.6/3.8 classifier over layer 6. The two heads share one encoder pass.

| Candidate | Original BA | Topic-held-out BA | Seed 103 BA | Seed 271 BA |
| --- | ---: | ---: | ---: | ---: |
| Verified V5 recipe | 42.97% | 39.56% | 42.30% | 42.63% |
| Expanded Claude, final layer | 43.23% | 39.97% | 42.08% | 43.60% |
| Multi-layer Claude, V5 data | 43.60% | 41.19% | 42.93% | 43.71% |
| Multi-layer Claude, expanded data | 44.23% | 41.19% | 43.27% | 44.64% |
| Official-only Gemini layer 6 | 43.49% | 40.00% | 42.71% | 42.86% |
| Joint Claude and Gemini correction | 44.75% | 41.68% | 43.60% | 44.90% |

The joint correction gained **1.78 percentage points** over V5 on the original folds, with a prompt-paired 95% interval of **+0.86 to +2.60 points**. Topic change was **+2.12 points** with an interval of **+1.30 to +2.98**. The original paired interval versus the Claude-only correction was **+0.07 to +1.00 points**. Alternate splits reuse the official corpus and their intervals measure conditional sampling uncertainty. Multiple exploratory comparisons and repeated use of this corpus limit confirmatory interpretation. [Baseline](baseline_metrics.csv) [Claude factorial](claude_results.csv) [Gemini and provider models](providers_results.csv) [Joint correction](ensemble_results.csv)

## Data scaling and provenance

V6 used the existing audited release. All nine canonical Parquets and the pinned production artifacts passed SHA-256 checks. V6's external training corpus contains 21,386 Tier A rows, including 21,005 Claude passages and 381 Gemini passages. The normalized overlap between V5's 5,000 external training rows and the V6 release was 4,435. The lockbox's 60 prompt strings had zero exact matches and zero four-gram cosine matches at 0.82 against 108 earlier evaluation prompts. The check also found zero normalized-text overlap. Undetected paraphrased ancestry remains possible.

Claude-only scaling at fixed final-layer architecture peaked at 43.38% for 10,000 rows on the original folds. Full data reached 43.23%, with a paired interval versus V5 of −0.33 to +0.85 points. A second full-data seed yielded 43.01%. Class-, prompt-, source- and joint-balanced sampling and simple external pretraining failed to provide a reliable original-fold gain at this budget. The positive factorial result comes from the representation and data combination.

The Gemini corpus contains 128 Gemini 3.1 Pro Preview, 127 Gemini 3.6 Flash and 126 Gemini 3.8 Flash passages. It contains zero verified Gemini 3.7 Flash passages. The best pair model in the primary environment uses official data only. Its 73.67% conditional pair accuracy contrasts with 68.00% for the pooled layer-6 pair model. The joint correction leaves Gemini 3.1 Pro Preview, Gemini 3.7 Flash and the full Google provider mass at their base probabilities. Unresolved sources stayed quarantined. [Coverage](../data/class_coverage.csv) [Quarantine recovery](quarantine_recovery.md) [Lockbox lineage](lock_lineage.json)

## Resource use

Three single-pass LUSR extractions pooled all 12 transformer layers on the 4 GiB RTX 3050. The 21,386-row external pass took 119.63 seconds, with approximately 454 MiB peak CUDA allocation. The external mean and position-zero FP16 caches occupy about 752 MiB together. The three caches total about 1.00 GiB. The extraction never persists token-level states. The Claude scaling process was observed at a peak resident working set of about 1.55 GiB. Peak RAM was not logged for the extraction itself. [Runtime measurements](runtime_benchmarks.csv)
