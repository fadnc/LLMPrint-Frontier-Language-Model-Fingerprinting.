# V4 dataset audit

The official training file contains **2,699 passages**, **150 prompts**, **18 model labels** and **six providers**. There are 149 prompt groups of 18 passages and one group of 17 with Claude Fable 5 absent. Seventeen classes have 150 rows and Claude Fable 5 has 149. The word-count range is 36 to 274, with median 101 and 2,658 passages in the nominal 40 to 250 range. No exact normalized duplicates, multiline passages, Markdown headings or fenced code were detected in these raw passages. Original Unicode and formatting remain intact in model inputs. [Official data](https://www.kaggle.com/competitions/name-that-llm/data) [Official evaluation description](https://www.kaggle.com/competitions/name-that-llm/overview/description)

The community corpus public train.csv was redownloaded, byte-matched the local copy and carries CC BY 4.0. The prior ancestry and route screen retained 7,014 of 13,141 rows across eight exact classes and quarantined 1,852 related rows plus 4,275 unresolved labels. That source's metadata and text distribution differ from official passages. [Public source](https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance) [Prior eligibility evidence](../v2/external_data_audit.md)

The Claude corpus bytes and CC0 grant were verified in the earlier source audit. Of 24,153 passages, 3,857 are official-prompt replays. V4 used only the already screened 19,910-row artifact for source diagnosis. The Claude and community pools were not combined. Public provenance is publisher-attested and raw request receipts are unavailable. Known generation parameters and format normalization can act as source signatures. [Screening and provenance](../v3_1a/claude_source_audit.md)

- [Official counts](dataset_counts.json)
- [Topic assignments](topic_assignments.csv)

The existing official-data audit found zero near-duplicate pairs using character 4-gram TF-IDF cosine at a 0.90 threshold. It flagged 29 passages with literal model or provider names, which include incidental mentions and require context to interpret. It detected no Unicode replacement characters or disallowed control characters.

## Label and source probes

A text-only hashed word unigram/bigram probe measured 21.22% balanced accuracy for exact model, 39.53% for provider and 67.41% for the five exploratory topic clusters on prompt-disjoint folds. The topic labels are derived from prompt-average lexical content using 24 SVD dimensions and five k-means clusters. The cosine silhouette of 0.146 indicates modest separation. This topic partition is an evaluation design fitted without author labels, without treating the clusters as independently annotated categories.

A separate closed-set diagnostic predicted the 150 **seen** prompt identities with 98.00% balanced accuracy while holding out model classes. This demonstrates how recognizable prompt content is. It is not an estimate for unseen prompt identities. A Claude source probe on 1,499 rows with prompt-ancestry grouping separated official and screened external samples at 62.17% balanced accuracy. Cross-source five-way Claude attribution reached 38.16% from external to official and 40.67% in reverse. Neither direction is directly comparable with full 18-class B.

The current public community train.csv SHA-256 matches the local copy at `83416cf6f88ce641e9f48fc3c606727d2690feb381fe0997ebccd230599f2069`. Prior exact-prompt and near-duplicate screens remain the corpus admission rules. The official training CSV SHA-256 also matches the original audited release.

- [Nuisance and source probes](fresh_split_probes.csv)
- [Source mixing](source_adaptation.csv)
