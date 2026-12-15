# LLMPrint V14 checkpoint

## Status

V9-B remains the production champion at public balanced accuracy 0.607 (submission 59913498, notebook version 1). V9-C (0.605) and V7 (0.586) remain rollback candidates. V14 ran only offline analyses on archived official OOF predictions. No V14 submission was made.

## OOF complementarity

The archived V5 OOF matrix and V12 frozen Qwen layer-2 OOF matrix align to all 2,699 official IDs, 150 prompt groups, the same five seed-42 folds and the verified official training checksum. V5 scored 0.4297 BA, Qwen layer-2 scored 0.4049, and Qwen likelihood scored 0.1545. Layer-2 OOF corrected 374 V5 errors and introduced 441. A post-hoc 25% geometric V5/Qwen blend scored 0.4630, with paired prompt-bootstrap interval for the difference of +0.0167 to +0.0485. This blend was selected after inspecting the same OOF predictions, so the score is exploratory and optimistic. V9-B has no aligned OOF matrix. These findings do not establish a V9-B improvement.

## Context correction

Context tests used an exploratory fixed 25% geometric V5/Qwen blend and unchanged Qwen layer-2 embeddings. On complete held-out folds this base scored 0.4630 BA. Semantic kNN correction at strength 0.10 averaged 0.4589. Mutual kNN at strength 0.10 averaged 0.4597. Higher correction strengths degraded further. Under 75%, 50% and 25% row retention, context corrections remained at or below the base on average. Singleton inference returns the independent base probabilities exactly. No contextual correction qualifies for deployment. The base blend itself is exploratory because its strength was selected on the same OOF set.

These experiments use held-out-fold rows as the inference batch and do not use labels to form neighbors. Random retention trials assess incomplete-batch sensitivity. They do not constitute independent external validation or topic-held-out confirmation. The tested methods do not cover every context hypothesis in the V14 prompt, including a separately trained semantic encoder, provider-conditional graph correction, or learned batch-prior calibration.

## Likelihood and reader paths

The existing PB115 features are for GLM siblings and do not provide a verified dynamic-input extractor. The approximately 395.7 GB GLM mirrors remain blocked by unresolved conversion provenance and rights. No new eligible official GLM checkpoint evidence was found in this checkpoint. The class-tagged GPT adapter still lacks resolved training-source and usage-right evidence, so genuine conditional likelihood remains blocked. Public L24, Native Q8 and CL5/CL6/CL7 readers still lack verified fold correspondence and/or provenance needed for unbiased evaluation. No new reader was executed.

## Runtime and deployment

The measured 4,000-row V9-B runtime-only diagnostic completed in 1,589.65 seconds on two T4 GPUs. It used repeated official passage text, measured no accuracy, and passed the output schema checks. V9-C took 16,480.40 seconds for the same runtime-only scale, including 14,906.76 seconds in ATLAS. V9-B is substantially faster and has the higher verified public score. No V14 candidate qualified for submission.
