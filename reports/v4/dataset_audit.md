# V4 dataset audit

The official training file contains **2,699 passages**, **150 prompts**, **18 model labels** and **six providers**. There are 149 prompt groups of 18 passages and one group of 17 with Claude Fable 5 absent. Seventeen classes have 150 rows and Claude Fable 5 has 149. The word-count range is 36 to 274, with median 101 and 2,658 passages in the nominal 40 to 250 range. No exact normalized duplicates, multiline passages, Markdown headings or fenced code were detected in these raw passages. Original Unicode and formatting remain intact in model inputs. [Official data](https://www.kaggle.com/competitions/name-that-llm/data) ? [Official evaluation description](https://www.kaggle.com/competitions/name-that-llm/overview/description)

The community corpus public train.csv was redownloaded, byte-matched the local copy and carries CC BY 4.0. The prior ancestry and route screen retained 7,014 of 13,141 rows across eight exact classes and quarantined 1,852 related rows plus 4,275 unresolved labels. That source's metadata and text distribution differ from official passages. [Public source](https://www.kaggle.com/datasets/alisheryusufov/name-that-llm-13k-api-responses-with-provenance) ? [Prior eligibility evidence](../v2/external_data_audit.md)

The Claude corpus bytes and CC0 grant were verified in the earlier source audit. Of 24,153 passages, 3,857 are official-prompt replays. V4 used only the already screened 19,910-row artifact for source diagnosis. The Claude and community pools were not combined. Public provenance is publisher-attested and raw request receipts are unavailable. Known generation parameters and format normalization can act as source signatures. [Screening and provenance](../v3_1a/claude_source_audit.md)

- [Official counts](dataset_counts.json)
- [Topic assignments](topic_assignments.csv)
