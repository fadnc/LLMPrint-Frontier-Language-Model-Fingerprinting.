# Independent validation

## Official and fresh topic environments

The replay reproduced V4's 42.04% balanced accuracy and B's 40.23% on the pinned official folds. The fresh topic partition uses case-normalized hashed word unigrams and bigrams, 24-dimensional truncated SVD, L2 normalization and five k-means clusters with a predeclared seed of 571. Cluster assignments use no exact-model labels. Each holdout refits both complete B and V4 recipes on the other topics, including all lexical estimators, LUSR and LUAR heads and the Claude specialist. The fixed external Claude training pool is the one used in V4.

B reached 38.23% balanced accuracy. V4 reached 39.00%, with a +0.78-point delta and 95% paired interval of -0.33 to +1.92 points. This is a fresh partition of a reused corpus. The earlier V4 topic partition reported 37.23% versus 39.04%. The positive point estimates reproduce direction while the new interval is inconclusive.

[Fresh topic results](refit_topic_571.csv) [Topic membership](topic_partition_571.csv)

## Locked independent-source cohort

The pre-frozen 300-row sample spans 60 prompt groups and five eligible Claude classes. V4 led B 44.00% to 43.33% conditional balanced accuracy. The paired 95% interval for its gain is -2.67 to +4.33 points. V4 improves conditional log loss from 1.453 to 1.382. Evaluation uses only probability columns for the five supported labels and does not measure full-taxonomy attribution. Full V4 CPU inference and schema readback also reproduced all three archived competition example predictions exactly.

[Conditional metrics](external_conditional_scores.csv) [Provenance limits](external_data_audit.md)

The same source also supplied a separate four-class direct-OpenAI cohort on 60 complete prompts. Exact requested and returned IDs were required. The dated GPT-5.5 label was excluded because no independently verified mapping to the competition's unversioned label was established. The 240 rows cover GPT-5.6 Luna, Sol, Terra and GPT-6 Astra. There were zero screened prompt and response overlaps against the same reference corpora. Both B and V4 scored 36.25% conditional balanced accuracy. The V4-minus-B paired 95% interval was -4.17 to +3.76 points. This is a second label-family evaluation from the same public collection, with the same provenance limits. [OpenAI freeze](external_openai_manifest.json) [Conditional results](external_conditional_scores_openai.csv)
