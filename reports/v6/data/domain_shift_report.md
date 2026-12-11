# Domain shift in the screened V6 sources

The reference has 2,699 official training passages, median 101 words. Reported source scores are balanced-sample, class-matched nearest-neighbor source identification using frozen LUSR embeddings. Comparisons exclude identical prompt IDs and the query itself. The official and external ancestry ID namespaces differ, so this restriction complements the separate cross-source ancestry screen. Fifty percent is the balanced chance reference. Higher results flag distribution shift and do not measure model attribution.

| Source | Role | Rows | Median words | Matched official median | LUSR source accuracy | Vocabulary JS distance |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| kaanefekeles/ntl-claude-api-generations | training | 17,968 | 102 | 104 | 50.2% | 0.369 |
| lxdlxdlxd/ntl-synth-generations-v1 | training | 1,650 | 108 | 103 | 57.7% | 0.387 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | training | 1,768 | 96 | 105 | 62.1% | 0.377 |
| seyitkaangunes/ntl-extra-api-passages | evaluation | 300 | 104 | 104 | 63.1% | 0.436 |

The measurement file includes punctuation rates, multiline and list markers, sentence-count estimates, vocabulary richness, sampled lexical topic counts and prompt openings. Topic counts use the historical lexical partition as a proxy. Source differences justify source-stratified comparisons, especially for length and typography. The frozen diagnostic ran in about 120 seconds and fitted no attribution model.

[Measurements](domain_shift_measurements.json) [Per-model/source distribution](source_distribution.csv)
