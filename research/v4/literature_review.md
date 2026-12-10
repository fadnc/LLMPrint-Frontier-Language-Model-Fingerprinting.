# V4 literature review

## Learning Universal Authorship Representations

**Rafael Rivera Soto, Olivia Miano, Juanita Ordonez, Barry Chen, Marcus Bishop and Nicholas Andrews, EMNLP 2021.** Learns an authorship embedding from groups of texts by the same author and evaluates transfer across domains. The published LUAR-MUD checkpoint is an Apache-2.0, 82.5M-parameter feature extractor with a custom episode interface and 512-dimensional output. Human-authorship transfer does not establish discrimination between closely related frontier models. V4 evaluates a single passage per episode to preserve independence and compares a frozen linear head with cached LUSR. [Paper](https://aclanthology.org/2021.emnlp-main.70/) ? [Checkpoint and license](https://huggingface.co/rrivera1849/LUAR-MUD)

## Few-Shot Detection of Machine-Generated Text using Style Representations

**Rafael Rivera Soto, Kailin Koch, Aleem Khan, Barry Chen, Marcus Bishop and Nicholas Andrews, ICLR 2024.** Tests style embeddings for few-shot machine-text detection and reports transfer under several data shifts. The paper addresses detection and few-shot adaptation, which differ from closed-set attribution across 18 frontier models. The LUAR repository provides experimental code. V4 compares frozen checkpoints before training new contrastive losses. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7e54a2592e3f51b9bed625a780310424-Abstract-Conference.html) ? [Implementation](https://github.com/llnl/LUAR/tree/main/fewshot_iclr2024)

## Unsupervised Style Representation Learning for AI-Text Detection via Paraphrase Inversion

**Rafael Rivera Soto, Barry Chen and Nicholas Andrews, June 2026 preprint.** Uses paraphrase inversion with a frozen semantic encoder to learn a style representation without author labels. The public MIT LUSR model card identifies a RoBERTa feature extractor and provides Safetensors. A style-oriented objective can reduce semantics without eliminating topic or source information, and the paper does not validate these competition labels. V4 probes the frozen representation under prompt and topic holdouts. [Preprint](https://arxiv.org/abs/2606.10099) ? [Checkpoint](https://huggingface.co/rrivera1849/LUSR)

## Ghostbuster: Detecting Text Ghostwritten by Large Language Models

**Vivek Verma, Eve Fleisig, Nicholas Tomlin and Dan Klein, NAACL 2024.** Uses token statistics from weaker reference models and a learned classifier to detect machine writing without generator log probabilities. Its binary labels and reference ensemble differ from the present source-attribution task. V4 treats small-reference likelihood, token rank and entropy summaries as incremental scalar features. DistilGPT2 is an Apache-2.0 reference checkpoint. [Paper](https://aclanthology.org/2024.naacl-long.95/) ? [Reference model](https://huggingface.co/distilbert/distilgpt2)

## Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text

**Abhimanyu Hans, Avi Schwarzschild, Valeriia Cherepanova, Hamid Kazemi, Aniruddha Saha, Micah Goldblum, Jonas Geiping and Tom Goldstein, ICML 2024.** Compares likelihood-related quantities across two reference models for zero-shot machine text detection. A detection threshold cannot be treated as a source classifier. If one-reference features help under grouped and source shifts, compare a second compact reference under the same protocol. [Paper](https://proceedings.mlr.press/v235/hans24a.html)

## WILDS: A Benchmark of in-the-Wild Distribution Shifts

**Pang Wei Koh, Shiori Sagawa, Henrik Marklund and colleagues, ICML 2021.** Uses known environments to measure real distribution shifts and shows persistent gaps between in-distribution and out-of-distribution results. V4 borrows the idea of reporting worst-environment performance. Synthetic perturbations on reused Kaggle training data are proxies and cannot replace a genuine untouched target environment. [Paper](https://proceedings.mlr.press/v139/koh21a.html)

## In Search of Lost Domain Generalization

**Ishaan Gulrajani and David Lopez-Paz, ICLR 2021.** DomainBed compares domain generalization methods under explicit model-selection protocols. Its emphasis on ordinary empirical risk minimization as a strong control argues for lightweight official-only and source-balanced baselines before domain-invariant learning. Image benchmark conclusions cannot be transferred directly to text. V4 uses a predeclared worst-environment rule and nested controls. [Paper](https://openreview.net/pdf?id=lQdXeXDoWtI) ? [DomainBed](https://github.com/facebookresearch/DomainBed)

## Offline syntax resource

The pinned English NLTK averaged perceptron tagger is listed as MIT-licensed in the official data index. It enables POS counts and sequences, while dependency relations and parse depth require a separate parser. POS mistakes can track domain or formatting shifts, which makes source probes useful. [NLTK tagger](https://www.nltk.org/api/nltk.tag.perceptron.html) ? [Data package metadata](https://github.com/nltk/nltk_data/blob/gh-pages/index.xml)
