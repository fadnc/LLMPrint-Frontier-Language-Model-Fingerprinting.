# LLMPrint V11 research checkpoint

**Date:** 2026-12-14
**Branch:** `research/v11-provider-specialists`
**Scope:** Reuse completed V6 Claude/data/layer analyses; run a controlled, fold-local Gemini specialist study; assess whether any candidate justifies replacing or extending V9-C.

## Decision

**Keep V9-C as production champion at public balanced accuracy 0.605 (Kaggle submission 59795450). Do not submit a V11 candidate in this checkpoint.** The new official-only three-class Gemini specialist produced a small positive V5-OOF change across four repeated evaluation environments, but every paired prompt-bootstrap interval crossed zero. V9-C has no verified aligned OOF matrix, so the V5 integration result cannot establish a gain for the production ensemble.

## Gemini external data and integrity

The V6 corpus manifest reports 21,386 admitted Tier A rows overall. The Gemini subset contains 381 records from `prvsiyan/prvsiyans-extended-name-that-llm-dataset`: 128 Gemini 3.1 Pro Preview, 127 Gemini 3.6 Flash, and 126 Gemini 3.8 Flash; no Gemini 3.7 Flash rows are admitted. The 381 records have 378 prompt ancestry groups; three groups contain two different model responses. There are no duplicate same-class ancestry pairs. The corpus is the direct Google route and carries the source's CC BY 4.0 declaration. A V11 review found Google's current general terms restrict using Google-generated content to develop ML models, while Gemini API terms prohibit models competing with Gemini; the applicable generation-time terms and scope for this attribution task remain unresolved. Publisher license and Tier A provenance do not establish provider permission. External-only and pooled results below are retained as exploratory records but quarantined from candidate qualification and future use until the blocker is resolved. See `gemini_rights_review.md`.

Before fitting, the script verified the official training CSV hash, publisher-attested Parquet hash (`b1ff51cda598e6487bffdf0a50d0496952d1134c69532021a192d866e9b4612f`), exact cache row fingerprints, admitted source, route, tier, and label coverage. The prior 300-row Claude lockbox was not read. Official/external overlap audits and quarantines remain governed by the V6 corpus audit.

## New controlled experiment

The experiment trained multinomial logistic heads on cached frozen LUSR mean-pooled layer 6 and concatenated layers 6+12. StandardScaler and the classifier (`C=0.12`) were fit inside each held prompt fold. Conditions were official-only four-way Gemini; official-only, external-only, and equal-class/source pooled three-way Gemini (3.1/3.6/3.8); and corresponding 3.6/3.8 sibling-pair controls. All comparisons reused exact V5 fold assignments for original seed 42, topic holdout, and grouped seeds 103 and 271. A fixed 0.30 arithmetic mass-preserving correction was evaluated against aligned V5 OOF probabilities.

### Main results: layer-6 view

| Specialist | Original conditional BA | Original full-18 BA change | 95% paired prompt CI | Topic full-18 BA change | Seed 103 change | Seed 271 change |
|---|---:|---:|---:|---:|---:|---:|
| Official 4-way Gemini | 0.480 | -0.0030 | [-0.0111, +0.0056] | +0.0030 | -0.0011 | -0.0044 |
| Official 3-way (3.1/3.6/3.8) | 0.649 | +0.0026 | [-0.0037, +0.0089] | +0.0007 | +0.0041 | +0.0011 |
| External-only 3-way* | 0.511 | -0.0044 | [-0.0119, +0.0030] | +0.0044 | -0.0030 | -0.0044 |
| Equal-class/source pooled 3-way* | 0.627 | -0.0019 | [-0.0093, +0.0048] | +0.0037 | +0.0011 | -0.0011 |
| Official 3.6/3.8 pair | 0.737 | +0.0052 | [+0.0007, +0.0100] | +0.0044 | +0.0041 | +0.0022 |
| External-only 3.6/3.8 pair | 0.593 | -0.0033 | [-0.0089, +0.0022] | +0.0033 | +0.0015 | -0.0015 |
| Equal-class/source pooled 3.6/3.8 pair | 0.680 | -0.0011 | [-0.0067, +0.0044] | +0.0044 | +0.0037 | +0.0030 |

The three-way official correction leaves Gemini 3.7 probabilities unchanged exactly. Its full-metric original OOF results were BA 0.4323, macro F1 0.4249, log loss 1.7287, Brier 0.7315, ECE 0.1355; V5's original baseline BA was 0.4297. On topic holdout, BA was 0.3963 versus 0.3956 for V5. Changes are modest, with uncertainty crossing zero. The four-way specialist was worse on original and both fresh grouped seeds. Layer 6+12 conditional scores varied by environment; the experiment did not integrate that view into full 18-class probabilities. Complete metrics are in `gemini_specialist_results.csv`.

*External-only and pooled results were run before the current terms review, relying on the earlier V6 “admitted” status. We should have checked current provider terms before fitting those arms. They are not eligible candidate evidence and are quarantined from future reuse pending source-time terms review or written permission. The experiment script now disables external-training arms by default.

The pairwise result recovers the previously reported V6 official Gemini 3.6/3.8 correction; it is a reproduction/control, not a new discovery. It does not justify another deployment blend, especially because V9's stronger reader ensemble cannot be evaluated with this OOF matrix.

## Claude, source transfer, and layer evidence reused from V6

These are historical V6 results, not reruns or independent confirmations. V6 reproduced V5 at 0.4297 original grouped BA. Its multi-layer Claude specialist (LUSR layers 6+12) with expanded external data reached 0.4423, with a paired original-fold interval of approximately +0.46 to +2.01 points versus V5; a joint Claude+Gemini correction reached 0.4475 (+1.78 points; interval +0.86 to +2.60). These findings are from repeated use of the official corpus and a previously opened external lockbox; they are not evidence of improvement over V9-C. The V6 Claude scaling search peaked at 10,000 examples for one final-layer comparison but the interval included zero; several balancing and adaptation variants were inconclusive. V6 held-source conditional Claude BA was 0.558 (Kaan), 0.585 (LXDLX), and 0.586 (Prvsiyan). Consult copied V6 CSVs in this directory and the V6 report for the complete rows and caveats.

The 21,005 Claude passages are not all new relative to V5: 4,435 normalized passages overlap V5's 5,000-row external training sample. The V10 sparse TF-IDF external-pooling experiment reduced full BA from 0.3122 to 0.2571 (paired interval -0.0710 to -0.0391), but that result is specific to that sparse classifier and does not establish that conditional neural specialist adaptation is harmful.

## V9, new public Qwen system, and likelihood work

V9-C is the verified public champion: V7 + ATLAS + ModernBERT + DeBERTa, submission 59795450, BA 0.605. V9-A scored 0.587; V7 scored 0.586. None of these public comparisons isolates component contributions, and V9-C has no verified aligned OOF matrix. We did not train or evaluate fusion against V9-C probabilities.

Nihal Sulaiman's current project page reports a 38,935-row/15-dataset training pool, Qwen3-8B prompt-grouped OOF BA 0.615, Llama-3.1-8B OOF BA 0.596, and public BA 0.663. It warns against evaluating full-data-trained models in sample. The public page inspected did not provide a pinned inference checkpoint or fold artifact; the 0.663 result is author-reported and was not reproduced. Details are in `public_qwen_reader_review.md`.

No new Qwen multi-depth extraction or Qwen LoRA training was run; the completed new representation study reuses cached LUSR features and is not an L24 reproduction. No new reference-model likelihood, class-tagged GPT likelihood, or GLM inference was run. The class-tagged GPT source-use status remains unresolved; GLM mirrors lack verified conversion provenance and rights. Precomputed PB115 feature results are not genuine hidden-text likelihood extraction. See `reference_likelihood_results.csv`.

## Resource and deployment status

The new experiment reused the prior FP16 LUSR layer caches (official 2,699 × 12 × 768; external 21,386 × 12 × 768). The classification stage used CPU and no transformer model was loaded. Exact elapsed time and peak process RAM were not instrumented. Historical V6 LUSR external extraction took 119.63 s on the local RTX 3050, with 475,443,200 bytes peak allocated VRAM. V9-C's completed hidden Kaggle run did not expose full inference duration or peak resources through the CLI; its prior three-row diagnostic is not a full-size benchmark.

No V11 Kaggle notebook was created or submitted because the only new gains were measured against V5 and were statistically inconclusive; a V9-C comparison is not possible without valid OOF or an untouched eligible evaluation cohort. V9-C remains champion, V7 remains rollback. No Kaggle quota was spent.

## Next research decisions

1. Keep V9-C. Do not deploy the V5-based Gemini correction without valid V9-aligned OOF or a genuinely independent cohort.
2. The highest-value next step is a fold-specific V9-compatible evaluation path, or an independently collected and locked cohort with exact model provenance and cleared terms. Do not reconstruct fold assignments using labels or call full-data predictions OOF.
3. The official-only three-way Gemini head is a candidate for a later V9 comparison; external-only and pooled variants should not be prioritized.
4. Prior V6 Claude+Google results merit V9 comparison only after aligned predictions exist. Do not tune on the opened Claude lockbox.
5. Continue public Qwen and likelihood artifact recovery in parallel only where exact artifact identity, use rights, and provenance can be established.

## Reproduction

- Experiment: `python scripts/v11/run_gemini_specialists.py`
- Configuration: `configs/v11/gemini.yaml` (the script's predefined choices are recorded here; seeds/partitions come from archived V6 fold manifests).
- Probability correction: `src/llmprint/v11/specialists.py`
- Tests: `tests/v11/test_specialists.py`
- OOF predictions and specialist probabilities: `artifacts/v11/predictions/` (local artifacts, not Git-tracked by default).
- New results: `gemini_specialist_results.csv`, `gemini_input_audit.json`.
- V6 historical rows: `claude_specialist_results.csv`, `data_scaling_results.csv`, `multidepth_results.csv`, `source_heldout_results.csv`.
