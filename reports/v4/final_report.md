# V4 findings and deployment decision

## Verified baseline and distribution shifts

V4 became the production champion after scoring **0.401** on Kaggle. B remains the frozen comparison baseline at **0.398**. Its exact pinned artifacts reproduced the three archived Kaggle CPU predictions. Its historical grouped OOF balanced accuracy is **40.23%**. The interactive match checks the deployment mechanics only.

| Held-out batch condition | B | C | D | E | V3 | V3.1a |
|---|---:|---:|---:|---:|---:|---:|
| Full original folds | 40.23% | 40.67% | 46.60% | 44.60% | 44.82% | 45.34% |
| 75% prompt coverage | 40.24% | 40.50% | 45.91% | 44.30% | 44.59% | 44.55% |
| 50% prompt coverage | 39.81% | 40.44% | 44.16% | 42.69% | 43.31% | 43.43% |
| 25% prompt coverage | 40.17% | 39.85% | 40.29% | 39.57% | 40.84% | 41.13% |
| Singleton replay | 40.23% | 40.67% | 40.67% | 40.23% | 25.45% | 25.53% |
| Strong class thinning | 39.55% | 40.30% | 44.82% | 43.72% | 43.36% | 43.72% |

Coverage and class thinning are means over five predetermined repetitions. Replay applies the same held-out classifiers to changed validation batches, with fold-local graphs rebuilt for D, E, V3 and V3.1a. Singleton inference changed 33.4% of D labels, 36.4% of E labels and about 64.5% of V3 labels relative to full-fold inference. B and C had no changes in cached replay. The collapse in D's margin, E's reversal under sparse prompt coverage and V3's singleton collapse demonstrate plausible ways for local gains to fail. Strong class thinning alone did not reproduce the complete public leaderboard reversal. The hidden distribution and its actual graph remain unobserved.

B's grouped balanced accuracy ranged from 32.75% among passages below 75 words to over 46% in the two longest strata. Its original provider accuracy was 75.58% and top-three exact-label accuracy was 73.77%. The strongest confusions include Gemini Flash versions, the GPT-5.6 variants, and the two GLM versions.

## Fresh splits and source shift

The separate frozen LUSR linear probe measured 35.53% to 36.30% across three deterministic grouped seeds, 36.86% with nested grouped regularization selection, and 33.52% on whole topic-cluster holdouts. These are fresh probe fits. Historical cached B through V3.1a probabilities are restricted to their original folds and their paired stress simulations. The corpus-derived topic partition uses no author labels and is an exploratory split design rather than ground truth for subject categories.

The Claude-only adaptation comparison on 749 official validation rows gave 36.70% BA with official-only training, 38.56% with external-only training, 41.35% with naive pooling, 41.23% with source balancing, and 40.96% with external pretraining followed by official updates. These five-class scores do not compare directly with 18-class B. The independent B-plus-Claude archived ablation is tracked separately.

## Literature and fingerprints

The literature supports independent, transfer-oriented author representations and domain-aware selection. The atlas finds strong associations for em-dashes and apostrophes as well as strong prompt dependence in some function-word features. These are corpus-level measurements with potential format, provenance and length confounders. POS sequences, discourse rates and statistical features use independent passage extraction and fold-local learned transforms. A dependency parser and exact discourse structure annotations were not used.

- [Champion reproduction](baseline_reproduction.md)
- [Dataset audit](dataset_audit.md)
- [Validation comparison](validation_comparison.csv)
- [Per-class and provider evidence](per_class_metrics.csv)
- [Calibration](calibration_metrics.csv)
- [Batch invariance and sensitivity](robustness_results.csv)
- [Source adaptation](source_adaptation.csv)
- [Literature review](../../research/v4/literature_review.md)
- [Fingerprint atlas](../../research/v4/fingerprint_atlas.md)

## Independent frozen encoder and likelihood ablations

| Original grouped folds | Balanced accuracy | Macro F1 | Paired 95% delta versus B |
|---|---:|---:|---:|
| LUAR head | 31.75% | 31.38% | -10.63 to -6.30 points |
| B + LUAR | 41.23% | 40.71% | -0.36 to +2.38 points |
| DistilGPT2 likelihood head | 15.33% | 13.45% | -27.07 to -22.67 points |
| B + DistilGPT2 | 40.75% | 40.07% | -0.45 to +1.48 points |

Both feature probes used a fixed 0.20 log-probability blend with B and the original prompt-disjoint folds. LUAR improved B's local ECE from 0.1325 to 0.0882. The reference-likelihood blend worsened it to 0.1740. Neither original paired interval establishes a gain. With cached weights on the RTX 3050, the 2,699-row LUAR extraction took 15.05 seconds with 203 MiB allocated peak VRAM, and DistilGPT2 took 115.81 seconds with 563 MiB. The reference model uses loss, log-rank, entropy, quantiles and first/last-half summaries under a 256-token cap. These runtimes are local and include model loading. They are not Kaggle benchmarks.

- [LUAR feature probe](luar_evaluation.csv)
- [Reference likelihood probe](distilgpt2_evaluation.csv)
- [Experiment registry](experiment_registry.csv)

## Candidate selection and held-topic check

The exploratory independent candidate averages two fixed predictions. One is B blended at 0.20 geometric weight with a frozen single-passage LUAR head. The other is B with the screened Claude specialist, reweighted only within Claude. Its original grouped BA is **42.04%** and macro F1 is **41.39%**, versus B's **40.23%** and **39.72%**. The paired original delta interval is **+0.70 to +3.00 points**. Across the measured row-subset and length environments, its worst balanced accuracy was **35.38%**, mean was **42.27%**, and worst paired environment mean remained **+0.55 points** above B. The ensemble was formulated after reviewing local component probes and remains exploratory.

Fresh topic-held-out refits reproduced a lower baseline of **37.23%** BA. The candidate reached **39.04%** BA and **38.26%** macro F1, a paired improvement of **+0.67 to +2.96 points**. The topic split inherits the same official examples and constitutes a different split protocol, not an untouched corpus. The two standalone additions each reached 37.45% on these splits.

The separate calibrated LUSR/LUAR nested ensemble trained weights and temperatures on inner prompt folds. Its arithmetic, geometric, fitted weight, and regularized stack scored 34.93%, 34.90%, 34.56%, and 33.12% respectively. The stack reached the optimization iteration limit in some folds. None approached the B baseline. In the classical ablation, B plus POS scored 40.04%, B plus discourse 39.56%, B plus statistics 39.52%, and B plus the soft dense hierarchy 34.26%. CatBoost, LightGBM and XGBoost blends also fell below B on the original folds. SVM and MLP solver convergence warnings are retained as limitations.

- [Candidate selection table](candidate_ranking.csv)
- [Fresh topic-held-out comparison](topic_candidate_comparison.csv)
- [Classical ablations](ablation_results.csv)
- [Tree ablations](tree_ablation_results.csv)
- [Nested ensemble results](nested_ensembles.csv)

Hard provider routing reduced B from 40.23% to 38.79% BA and increased log loss to 9.32. It forces zero probability for 12 to 17 models whenever it chooses a provider, which strongly penalizes mistakes. The final candidate preserves B's probabilistic routing and uses the screened Claude specialist only to redistribute within Claude. [Routing comparison](hierarchical_routing.csv)

## Where the candidate gains and loses

On the original folds, V4 improved top-three accuracy from 73.77% to 74.95%, log loss from 1.829 to 1.754, and multiclass Brier score from 0.761 to 0.741. Ten-bin ECE remained 0.1325 and provider accuracy dipped from 75.58% to 75.32%. The largest model-level recall gain was Claude Opus 4.6 (+10.0 points). Claude Opus 5, Qwen 3.8 Max and GLM 5.3 Flash each gained 4.0 points. GPT-5.6 Luna fell 3.3 points and GPT-5.6 Sol fell 2.0 points. Claude Fable 5 remained difficult at 14.09% recall.

- [Candidate per-class recall](candidate_per_class_metrics.csv)
- [Candidate confusion matrices](candidate_confusion_matrices.csv)
- [Candidate environment metrics and paired intervals](independent_candidate_robustness.csv)

## Production verification

On the full offline inference path with the local RTX 3050, V4 validated 4,000 passages in **94.78 seconds** and 6,000 in **104.36 seconds**. Peak RAM was **2.22 GiB** and peak allocated GPU memory was about **313 MiB**. The CPU example run validated all three ordered IDs with the 1.6.1 artifact slot. Reversal and singleton inference preserved all labels, with a maximum probability difference of **2.09e-7**. The public release checkpoint is pinned at revision `f1db50251805ed69b43cf4f72ea2f0e231f36a1c`.

- [4,000- and 6,000-row measurements](production_gpu_benchmark.csv)
- [CPU and invariance measurement](production_cpu_benchmark.csv)

The 4,000-passage local CPU rehearsal completed in **34 minutes 37 seconds** at **1.48 GiB** peak RSS, with all **4,000 labels** matching the GPU export on identical rows and IDs. LUSR consumed 22.32 minutes and LUAR 11.18 minutes. The additional 6,000-row CPU rehearsal was stopped to limit redundant local compute after the successful 6,000-row GPU rehearsal and complete Kaggle CPU score. [Full-size local CPU measurement](production_cpu_scalability_benchmark.csv)

## Kaggle execution

The private CPU diagnostic completed on notebook version 1 and validated 100 sampled official passages in 55.67 seconds. LUSR encoding took 35.11 seconds and LUAR encoding took 16.97 seconds. Peak process RSS was 1.36 GiB. The production CPU notebook also completed its example run on version 1. Kaggle accepted code submission `59639863` at 12:23:40 IST on December 10. Kaggle completed hidden-test scoring and returned **0.401**, a gain of **0.003** over B and **0.053** over V1. The scoring result was available by 12:55 IST. The 0.600 target remains 0.199 away. The public improvement is smaller than the 1.81-point local estimate. One leaderboard score, with the public test predictions unavailable, cannot establish a paired public confidence interval or isolate the source of the improvement. B's pinned production assets are preserved. The private V4 artifact dataset is pinned to version 1 and its manifest SHA-256 is `e294fc0a35a3578f16b2b8630c0a7a46ac60c6f01ada44e536af25d41`. The production and diagnostic notebook records include the four dataset versions and code hashes.

- [Kaggle CPU stage timings](kaggle_cpu_diagnostic.csv)
- [Kaggle production notebook](https://www.kaggle.com/code/fad1928/llmprint-v4-independent-cpu)
- [Kaggle diagnostic notebook](https://www.kaggle.com/code/fad1928/llmprint-v4-independent-diagnostic)
- [Kaggle submissions](https://www.kaggle.com/competitions/name-that-llm/submissions)
- [Execution manifest](execution_manifest.json)

## Limits and next research

The strongest direct test of the distribution-shift hypothesis would use a newly collected, eligible, exact-version corpus with unrelated prompt ancestries and a protocol fixed before seeing labels. For the current corpus, prioritize an independently defined held-topic partition and repeat the full B versus V4 comparison across multiple seeds. The existing repeated and nested full-corpus split results come from a frozen LUSR probe. Historical graph variants were replayed on their archived folds, without a full refit across every new partition. The external-source transfer analysis covers five Claude labels, with generation provenance attested by the publisher. A dependency parser, a second reference LM and representation fine-tuning remain untested.
