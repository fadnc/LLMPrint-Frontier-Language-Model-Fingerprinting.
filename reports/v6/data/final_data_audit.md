# V6 external data audit

## Acquisition and release

Kaggle confirmed V5 submission 59683300 at **0.409**. V6 is confined to data acquisition and audit on research/v6-data-scaling. No V6 attribution model was trained or submitted.

Discovery registered **136 dataset candidates** (132 Kaggle, four Hugging Face) and eight GitHub leads. The audit downloaded **nine new Kaggle datasets**, including one reference-only prompt release, and reused three historical passage datasets. Eleven publications contributed passage tables. Kaggle denied the Maniceet file and metadata requests with HTTP 403. Its public card was recorded without downloading restricted bytes.

Kaggle CLI 2.2.5 was authenticated and the D: drive had approximately 45 GiB free at startup. The primary Open Pool file contained **348,023 rows and 77 primary sources**. Its separate Gemini 3.7 routing-risk file contributed **13,141** audit rows. The 77-source inventory records published attribution, licenses and protocols. Across seven originals available locally, **83,839 aggregate rows** matched the normalized response hash and assigned model label in the original release. The match verifies repackaging, rather than authenticating the model endpoint itself.

Across audited passage tables there were **491,841 raw rows**, one empty row and **404,002 distinct normalized passages** among 491,840 nonempty rows. The exact audit found **87,838 repeated rows** across as many normalized clusters and zero distinct supported-label conflicts in those exact clusters. **470,154 rows** were quarantined or retained as duplicate citations. Separate counts for identity, license, lineage and all 18 labels are available in the linked tables. [Discovery](dataset_discovery.csv) [File inventory](dataset_inventory.csv) [Download manifest](download_manifest.json) [Original overlap](source_provenance.csv) [Exact duplicates](duplicate_analysis.csv) [Quarantine](quarantine_manifest.csv)

## Admitted corpus

The release is **21,386 Tier A rows across eight labels**, representing **6,223 distinct screened ancestry groups**. The directly published CC0 Claude source contributes 17,968, the public synthetic original contributes 1,650 and the extended original contributes 1,768. Strict and broader training exports contain the same rows because no Tier B record passed training admission. The source-balanced alternative contains 4,533 rows. The prompt-balanced export contains one row per model per ancestry. The two specialist exports contain 21,005 Claude rows and 381 Google rows. No non-target pretraining corpus was admitted.

| Model | Official | Admitted A | Locked B |
| --- | ---: | ---: | ---: |
| gpt-5.5 | 150 | 0 | 0 |
| gpt-5.6-luna | 150 | 0 | 0 |
| gpt-5.6-sol | 150 | 0 | 0 |
| gpt-5.6-terra | 150 | 0 | 0 |
| gpt-6-astra | 150 | 0 | 0 |
| gemini-3.1-pro-preview | 150 | 128 | 0 |
| gemini-3.6-flash | 150 | 127 | 0 |
| gemini-3.7-flash | 150 | 0 | 0 |
| gemini-3.8-flash | 150 | 126 | 0 |
| claude-fable-5 | 149 | 4,815 | 60 |
| claude-opus-4-6 | 150 | 4,694 | 60 |
| claude-opus-4-8 | 150 | 4,712 | 60 |
| claude-opus-5 | 150 | 2,004 | 60 |
| claude-sonnet-5 | 150 | 4,780 | 60 |
| qwen3.8-max | 150 | 0 | 0 |
| glm-5.3 | 150 | 0 | 0 |
| glm-5.3-flash | 150 | 0 | 0 |
| kimi-k3 | 150 | 0 | 0 |

The locked Seyit cohort has **300 Tier B passages from 60 prompt groups** and covers the five Claude labels. The release check found zero exact text or ancestry overlap with admitted training. V5's previous locked Claude and OpenAI cohorts were used only as protected references. Candidate ancestry IDs link normalized prompt strings and known Open Pool prompt keys. Reconstructed prompts and lexical similarity can miss paraphrases. Some original route metadata is publisher-attested, and provider receipts were not independently authenticated. [Class coverage](class_coverage.csv) [Identity by source and tier](model_identity_audit.csv) [Ancestry](prompt_ancestry_audit.csv) [Holdout protocol](independent_evaluation_protocol.md)

## Licensing and remaining gaps

The competition permits freely and publicly accessible external data. Original licenses and route terms govern the individual records. Anthropic's guidance explicitly covers noncompeting specialized classifiers. Google AI Studio forbids using its services to build competing models and describes generated-content conditions. The admitted Google subset came from original exact-route records with prompt lineage. OpenAI-derived rows remain quarantined pending route-specific terms and redistribution review. Z.ai terms explicitly restrict using generated content for external-model training absent applicable authorization. The Markbarney compilation uses Claude Code or OpenRouter and shares prompts with the Open Pool. It was held out of training admission pending route clearance. The Kilupy card reports CC BY 4.0 while Kaggle metadata says unknown, and the schema lacks distinct returned model IDs. The Google original with 25,449 rows has no prompt-text column and was held for ancestry verification. The 3.7 routing-risk population remains quarantined. [Competition](https://www.kaggle.com/competitions/name-that-llm/overview/description) [Anthropic output guidance](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) [Google Gemini API terms](https://aistudio.google.com/docs/terms) [OpenAI terms](https://openai.com/policies/services-agreement/) [Z.ai terms](https://chat.z.ai/legal-agreement/terms-of-service) [Licensing audit](licensing_audit.csv)

## Training strategy for a separately authorized phase

Use V5 and official-only training as comparisons. Try the new Claude data as a source-stratified specialist experiment first, with the frozen five-class cohort reserved for final evaluation. Run a separate Gemini 3.6/3.8 experiment with the small cleared set. Avoid broad 18-class pooling while ten labels lack external admissions and almost all admitted passages are Claude. Prioritize exact Google model-version evidence for 3.7, reproducible prompt lineage for the larger Google release, and creator-confirmed rights for legally unresolved sources before expanding to GPT or GLM. Use group-level validation and report both full-taxonomy and conditional performance.

## Near duplicates and publication overlap

The global lexical near-duplicate pass scanned all **404,002 normalized representatives** with bounded four-word shingle buckets. It verified 5,277 candidate comparisons and found **77 pairs** at word-trigram Jaccard of at least 0.82. Of these, 36 crossed dataset boundaries. Both members of every detected pair were already quarantined. Capped signatures and thresholded similarity make this an approximate screen. The separate candidate-versus-protected sparse comparison found 469 candidate prompt matches at its cosine threshold. Multiple matches can belong to the same ancestry. [Global near-duplicate summary](global_near_duplicate_summary.json) [Pair evidence](global_near_duplicate_edges.csv)

## Resource usage and final verification

The V6 working tree consumed **1.27 GiB** on disk, including download containers, staging tables, deduplication indexes, and canonical Parquets. Historical caches are referenced in place and are outside this total. All nine canonical files passed SHA-256 verification, and train and lockbox normalization hashes and ancestry IDs were disjoint. Domain diagnostics covered all four released training and evaluation sources. [Domain-shift report](domain_shift_report.md) [Corpus manifest](corpus_summary.json)
