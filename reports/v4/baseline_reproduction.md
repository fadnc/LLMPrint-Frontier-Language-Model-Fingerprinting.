# V4 champion reproduction

The training CSV matches the historical SHA-256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`. The original seed-42 split reproduced its saved assignments with all 18 labels and zero prompt overlap in every fold. The frozen component vectors and probabilities were aligned by official row ID and verified class order.

The lexical and neural manifests match the pinned Kaggle B deployment. All 42 lexical and 14 neural payload files passed SHA-256 validation. The reproduction used the original geometric average of fused, multiview lexical and frozen LUSR classifier probabilities. It recovered **40.2277% balanced accuracy** and **39.7218% macro F1**. Its canonical class-ordered OOF baseline is saved at `artifacts/v4/predictions/champion_b_oof.csv`.

A local CPU run with the pinned scikit-learn 1.6.1 slot returned the same two-column frame, ordered IDs and all three labels as the archived Kaggle CPU notebook output for B. These are interface checks on the interactive examples. The actual public score remains **0.398** on submission `59604234`.

Reconstructing V3 with two BLAS threads did not reproduce its saved probabilities. On the first fold the maximum probability difference was 0.00840. Using the original four-thread fit reproduced every archived historical model across all five folds to the specified numerical tolerance. V4 uses that setting for historical replay.

- [Execution manifest](execution_manifest.json)
- [Historical validation comparison](validation_comparison.csv)
