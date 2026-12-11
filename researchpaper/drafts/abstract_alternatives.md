# Title alternatives

Working title retained: **LLMPrint: A Systematic Investigation of Frontier Language Model Attribution through Stylometry, Neural Representations, and Generative Likelihood**. It names the project's methodological scope without claiming a novel algorithm or validated likelihood deployment.

Three alternatives:

1. **From Stylometry to Large Readers: An Audited Study of Frontier Language Model Attribution**
2. **Prompt Groups, Batch Effects, and Model Attribution: Lessons from a Frontier-LLM Benchmark**
3. **Evaluating Frontier Language Model Attribution under Prompt and Batch Shift**

# Abstract alternatives

These are alternate framings only. The main paper uses the abstract in `sections/00_abstract.tex`.

## A. Evaluation-centered

Attributing a short passage to one of several closely related language models is a more demanding problem than detecting whether text is machine generated. We document LLMPrint, a longitudinal study on an 18-model competition benchmark, spanning stylometric baselines, neural representations, external-data screening, likelihood features, and large pretrained readers. The official corpus contains 2,699 passages over 150 prompt groups. Prompt-grouped experiments and batch replay reveal that some gains under complete grouped batches are fragile under singleton or partial-batch inference. Public Kaggle scores improved from 0.348 for V1 to 0.586 for V7, but the V7 reader adapters lack valid out-of-fold predictions, so this external result cannot identify the cause of the gain. Precomputed likelihood features discriminate a two-model GLM subset at 94.67% conditional balanced accuracy, while a non-nested full-class fusion remains exploratory. These results support careful separation of hidden-test scores, conditional metrics, and reused-corpus validation; independent evaluation and model artifact lineage remain essential.

## B. Data-provenance-centered

We study exact-model attribution for short passages and the consequences of training-data provenance for evaluating it. LLMPrint evolved from character and word n-gram classifiers to frozen authorship representations, provider specialists, precomputed token-likelihood features, and a public Qwen3 adapter ensemble. An audit of 491,841 external records admitted 21,386 high-provenance examples across eight target labels after deduplication and ancestry screening, but the resulting corpus remained heavily concentrated in Claude. The strongest reported conditional result—94.67% balanced accuracy—concerns only the two GLM labels and uses precomputed features; it is not an 18-class result or a deployed extractor. V7 reached 0.586 public balanced accuracy, up from V1's 0.348, while its published adapters lack unbiased local out-of-fold evaluation. The project therefore illustrates both the potential and the limits of public leaderboard evidence when data identity, prompt ancestry, and model lineage are incomplete.

## C. Systems-centered

This paper reports an engineering and evaluation study of closed-set attribution among 18 frontier language models. We trace LLMPrint from a lightweight lexical-stylometric system through neural and transductive variants to a two-reader Qwen3 LoRA stack integrated with a lexical classifier. On the competition's hidden scoring process, the recorded public balanced accuracy increased from 0.348 to 0.586. Internal results do not form a single comparable learning curve: prompt-grouped and topic-held-out metrics reuse the official 2,699 passages, whereas public scores come from a separate hidden evaluation. Batch-sensitive systems sometimes showed large internal gains that did not transfer to public scores. Precomputed GLM likelihood features achieved 94.67% conditional discrimination within one sibling pair, but incomplete extraction provenance and non-nested fusion prevented deployment qualification. We provide a reproducible evidence registry, document failed and blocked experiments, and identify the independent evaluation and checkpoint-lineage work needed for stronger scientific claims.
