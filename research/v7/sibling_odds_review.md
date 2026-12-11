# Sibling Odds notebook review

## Files reviewed

- Local notebook: `name-that-llm-sibling-odds.ipynb`, 56 cells, SHA-256 `3d5ffd92697dd1f19f229ae05370ebcf55efba61dddfadfc40acca625cbe65c6`.
- Latest public source pulled with the Kaggle CLI: `base_scratch/sibling_odds_latest/0-721-preserve-glm-to-fable-corrections.ipynb`, SHA-256 `415209922211bc51134f4ebd756c5377cd6b62add1eeac397bf9b50c0ab5c23e`.
- Public notebook: https://www.kaggle.com/code/areebbb/0-721-preserve-glm-to-fable-corrections.

The public page title currently says 0.721. The local notebook narrative says a hidden scoring rerun reproduced 0.719. The latest pulled notebook describes a 0.730 GLM queue-ramp base and V64 additions, while its own table still marks V64 as scoring. Treat these as versioned author reports; do not merge their figures into LLMPrint validation results.

## Architecture and relevance

This is much larger than the V7 two-reader Qwen candidate. Its pipeline combines six text readers (Qwen3-14B, Qwen3-8B, Llama-3.1-8B, Qwen2.5-14B, a Qwen3-14B adapter, and DeBERTa), prefit lexical/style core votes, a native Qwen3-8B expert, a 27B Qwen3.8 reader, prompt-group inference, and selective real GLM-5.3 / GLM-5.3 Flash likelihood scoring. Later passes apply sibling and typography decisions. The notebook metadata attaches 27 datasets, 10 kernel sources, nine model sources and a Tesla T4 GPU; it disables internet.

The most important potential score gain is the broader reader ensemble plus actual GLM generative likelihood. Sibling Odds is a small final correction. When the GLM stage runs, it computes `delta = post_GLM_logits - base_logits`; within Claude, GPT and Gemini separately, it centers each class's delta by the family mean, clips it to [-3, 3], and adds 0.55 times that evidence to refined scores. It changes a prediction only when the old and new winners remain in the same family and the old top-two margin is below 0.8. This avoids changing provider assignment. The notebook says increasing the sibling-odds weight to 0.80 cost 0.002 public score.

The notebook also describes a class-tagged GPT sibling LM. Its reported offline panel is conditional on 600 official GPT passages: 0.672 for that head versus 0.713 for the stack, with a blended four-class BA around 0.748. This is the publisher's reported analysis, not an LLMPrint reproduction. The notebook estimates that this yields only about +0.0067 if translated to the full 18-way metric.

## Execution caveat

The local saved execution sets `FAST_COMMIT=True` because the visible test file has three rows and the rerun environment variable is absent. It writes placeholder `gpt-5.5` outputs in that interactive execution. That saved preview is not the claimed scoring run. Kaggle code-competition scoring reruns notebooks privately on the hidden data; the notebook relies on `KAGGLE_IS_COMPETITION_RERUN` to enter its full path. The hidden path has not been run by LLMPrint.

## Evaluation and deployment caveats

- This is a public reproduction, not an independently developed LLMPrint result.
- Several components depend on current-batch groups, queued scoring and Sinkhorn calibration; test them under partial-group and class-imbalance shifts.
- The notebook allocates about seven hours to its reader stack and starts the GLM stage with an 8.8-hour deadline against a nine-hour notebook limit. Runtime margin is narrow.
- It uses many artifacts. GLM segment provenance and redistribution/license status remain unresolved in our V7 artifact audit; public attachment alone is not sufficient evidence.
- The GLM artifacts and dependency set should be rechecked against the current release before use.
- The sibling-odds change alone does not explain a jump from 0.419 to above 0.6. The high-score lead is the complete reader + GLM-likelihood system.

## Next research action

Wait for the already-submitted two-stage Qwen candidate score. Then prioritize a staged reproduction of this pipeline: first resolve GLM artifact eligibility, then benchmark the smallest independently useful reader/likelihood stages on a realistic 4,000-row input. Keep all public-source claims separate from measured LLMPrint metrics and preserve V6 as champion unless an actual score exceeds 0.419.
