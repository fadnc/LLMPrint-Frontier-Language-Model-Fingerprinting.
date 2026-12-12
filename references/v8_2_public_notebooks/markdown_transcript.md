# Supplied notebook text inventory

All eight original notebooks were parsed as JSON. No notebook code or output payload was executed or deserialized.

## ntl-0730-queue-ramp.ipynb

Notebook SHA-256: `afaca8e43da70c0577d269caf8a20fe55cdd16a9d7974f41b22631d835c8535e`

### Markdown cell 0

# Telling sibling LLMs apart: token likelihood beats surface form
### A measured study of the GLM queue-ramp pipeline on *Name That LLM* (one version per day)

**This version:** ablation (D5): published + quote typographic masks off; not a floor candidate

**Abstract.** Most remaining errors in this competition are *sibling* confusions: two versions of one vendor's model
(Gemini 3.7 vs 3.8 Flash, the GPT-5.6 trio, GLM-5.3 vs its Flash). We test a five-step plan built on one principle:
separate siblings with token-level likelihood, and use typography only to rule out families. All measurements use
prompt-grouped 5-fold out-of-fold (OOF) predictions on the 2,699 labelled passages, with 1,000-draw prompt bootstrap
intervals, replaying the notebook's own decision layer. The GLM likelihood stage is the one lever that matters. It adds
+0.0496 balanced accuracy (95% CI +0.041 to +0.059) and lifts GLM-5.3 vs Flash pair
accuracy from 0.568 to 0.996. Character, token and word linear probes
stay near chance on every sibling pair (best 0.583). Typographic masks, sibling residual heads and binary
sibling classifiers each move less than 0.002 locally. The largest unsolved confusion is Gemini 3.7 vs 3.8 Flash
(92 OOF errors), where no open-weight sibling exists to score likelihood.
Each daily version re-runs the study, refreshes the review of public notebooks, and submits one change or ablation.

### Markdown cell 1

## 1. Introduction

*Name That LLM* asks which of 18 models wrote a passage, scored by balanced accuracy (macro recall). The 18 labels come
from 5 vendors, and 15 of them have a sibling in the same family. Vendor style (punctuation habits, formatting,
register) identifies the family well. Inside a family the passages are near-identical in style, so the leaderboard
is decided by sibling separation.

The public pipelines converged on one architecture: an ensemble of fine-tuned LoRA "readers" scores all 18 labels;
a GLM likelihood stage re-reads the passages most likely to be GLM with the GLM-5.3 and GLM-5.3-Flash weights;
a decision layer then applies Sinkhorn prior matching, sibling odds and typographic masks. This notebook is a byte
copy of the strongest such pipeline we could reproduce (public score 0.729, credited in Section 4.1 and at the end).
It adds a study of *why* the pipeline works on siblings and *what* is left.

**Contributions.** (i) A replay of the full decision layer on honest prompt-grouped OOF, so each component can be ablated
without spending submissions. (ii) The sibling plan D1-D5 run on that replay, with the decision rules applied as
written. (iii) Explainability at character, token and word level, showing where the sibling signal is and is not.
(iv) A daily loop that adapts the plan to new public notebooks and to the board.

### Markdown cell 2

## 2. Public approaches and notebooks review

**Lineage.** The public pipelines are one family tree. LumiBee's PB115 head (GLM-5.3 and Flash token log-probability
features into an 18-class LR + LightGBM) on 40% coverage → lightningv08's reader ensemble → mathleteutd's *GLM Queue
Ramp* (alpha 0.50 rising over queue positions 30-40%) → kozykappa's train-audited quote masks. That last one is our
floor. RanJeet Gupta's sibling odds and the published typographic invariants (spaced em dash, curly quotes, em dash)
sit in the decision layer of all of them.

**What public evidence says, and what we checked.**
* *Same-code reruns move 0.001-0.003* (paired board ablations, goodpjw2008). We therefore promote a knob-only change
  only at floor + 0.002, and read single-version deltas below that as noise.
* *Hard per-prompt assignment (Hungarian) helps grouped CV but not the board.* Our forum notes record a loss of
  0.009-0.017 on the board: the hidden test has few passages per prompt. Passages are treated independently here.
* *Title claims overstate.* We merged public notebooks whose titles claimed more than the best public score, each as
  a byte copy:

| merged notebook | our public score |
|---|---|
| kozykappa/0-731-exp-glm-ramp-train-audited-quote-masks (title claims 0.731) | **0.729** (new floor) |
| amanatar/0-731-upgraded-sota-forensic-cv-diagnostics (title claims 0.731) | 0.723 |
| kouxiang/ntl-r47b-bill123987-0-731-native-first-collision (title claims 0.731) | 0.721 |

**Most-voted public notebooks today** (title claim = score written in the title, not verified):

| notebook | votes | title claim | levers (from title) |
|---|---|---|---|
| [Starter Notebook for Name That LLM Competition](https://www.kaggle.com/code/martynaplomecka/starter-notebook-for-name-that-llm-competition) | 930 |  |  |
| [Name That LLM 0.702: All Public + What Failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) | 383 | 0.702 |  |
| [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) | 350 | 0.73 | GLM likelihood, LoRA readers |
| [0.680 | ModernBERT + LoRA + Sparse Ensemble](https://www.kaggle.com/code/lightningv08/0-680-modernbert-lora-sparse-ensemble) | 317 | 0.68 | LoRA readers, ensemble / blend |
| [0.702 | Soft Typography + GLM + Qwen3.8-27B LoRA](https://www.kaggle.com/code/lightningv08/0-702-soft-typography-glm-qwen3-8-27b-lora) | 266 | 0.702 | GLM likelihood, typographic masks, LoRA readers |
| [0.681 | Qwen3-Embedding LoRA + Qwen3.8-27B](https://www.kaggle.com/code/lightningv08/0-681-qwen3-embedding-lora-qwen3-8-27b) | 245 | 0.681 | LoRA readers |
| [0.730+ | Residual Sibling Gating + PB115 Hybrid](https://www.kaggle.com/code/ozertuu/0-730-residual-sibling-gating-pb115-hybrid) | 229 | 0.73 | sibling decision |
| [NTL | Kiro Reproduction + Residual after GLM](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm) | 201 |  | GLM likelihood |

**New since the previous daily snapshot:**

| notebook | title claim | levers |
|---|---|---|
| [Starter Notebook for Name That LLM Competition](https://www.kaggle.com/code/martynaplomecka/starter-notebook-for-name-that-llm-competition) |  |  |
| [Name That LLM 0.702: All Public + What Failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) | 0.702 |  |
| [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) | 0.73 | GLM likelihood, LoRA readers |
| [0.680 | ModernBERT + LoRA + Sparse Ensemble](https://www.kaggle.com/code/lightningv08/0-680-modernbert-lora-sparse-ensemble) | 0.68 | LoRA readers, ensemble / blend |
| [0.702 | Soft Typography + GLM + Qwen3.8-27B LoRA](https://www.kaggle.com/code/lightningv08/0-702-soft-typography-glm-qwen3-8-27b-lora) | 0.702 | GLM likelihood, typographic masks, LoRA readers |
| [0.681 | Qwen3-Embedding LoRA + Qwen3.8-27B](https://www.kaggle.com/code/lightningv08/0-681-qwen3-embedding-lora-qwen3-8-27b) | 0.681 | LoRA readers |
| [0.730+ | Residual Sibling Gating + PB115 Hybrid](https://www.kaggle.com/code/ozertuu/0-730-residual-sibling-gating-pb115-hybrid) | 0.73 | sibling decision |
| [NTL | Kiro Reproduction + Residual after GLM](https://www.kaggle.com/code/flexonafft/ntl-kiro-reproduction-residual-after-glm) |  | GLM likelihood |

### Markdown cell 3

## 3. Hypotheses

The plan rests on one principle: sibling differences live in the token distribution, not in semantics or surface
style. It turns that into five testable steps. Each has a decision rule fixed in advance.

| step | hypothesis | decision rule (applied as written) |
|---|---|---|
| D1 | Sibling confusions concentrate in a pool with a small top-2 gap (Δ < 0.32) whose top-2 labels share a family | pool < 50 per validation fold → widen Δ; > 200 → tighten to 0.25 |
| D2 | Typographic invariants work as *family filters*: they remove impossible families but cannot split siblings | hard mask costs > 5 pp recall on any class → use as a feature instead |
| D3 | Token likelihood under the candidate sibling's own weights resolves the hard pool | flips < 5 per fold → lower the threshold; > 30 → raise it |
| D4 | A dedicated binary classifier beats likelihood correction on the hardest pair | keep only if > 3 pp better on held-out rows and positive on the board |
| D5 | Each component earns its place | ablation Δ ≤ 0.002 → noise / invalid; retain only Δ > 0.003 |

Validation: prompt-grouped 5-fold (every prompt in exactly one fold, 150 prompts, about 540 rows per fold). One fold
plays the plan's "validation set". Random CV leaks a prompt's sibling passages across folds and is not used.

**Hypotheses adopted from public notebooks (updated daily):**
* **ATLAS stage** (seen in 2 new notebooks since 2026-12-08, to review): josephadamski91/teach-the-model-10-atlas, omerfarukmerey/0-663-0-660-v31-atlas-20

### Markdown cell 4

## 4. Implementation

**Pipeline (the code below, unchanged from the credited parent except where "this version" says so).**
1. *Readers.* LoRA-tuned Qwen3-14B / Qwen3-8B / Llama-3.1-8B readers, ATLAS and encoder members score all 18 labels (S10).
2. *Sinkhorn decision scores.* The batch posterior is pulled 30% toward a marginal that mixes the batch mean with the train prior.
3. *GLM likelihood stage (D3).* Rows are queued by GLM-5.3 + Flash mass and the top 40% are re-read by both GLM
   models (IQ3-XXS GGUF, llama.cpp). The PB115 head turns token log-probability statistics into an 18-class
   log-likelihood, blended with alpha 0.50 plus a ramp of 0.10 over queue positions 30-40%.
4. *Decision layer.* Sibling residual (typography LR per family), sibling odds (0.55, top-2 gap < 0.8), then the
   published masks and the train-audited quote masks (D2) as hard masks.

**Study harness (offline, not in this notebook's runtime).** `replay_final_stage.py` + `sibling_plan.py` replay steps 2-4
per prompt fold on honest OOF of the three main readers (q14v5 / q8v5 / ll8v5, weights 3/2/1). The PB115 head is
refit on the other four folds, and the residual head and quote-mask audit are fit on the other folds' text. The
module sources are extracted from this notebook, so the replay follows it. Replay floor OOF balanced accuracy:
**0.6946** (readers alone 0.6465). This sits below the public score because the replay
has 3 of the ~10 S10 members. Every number in Sections 5-9 is a *difference* against this replay floor.

**Daily loop.** Each day: harvest board results → refresh this study → review public notebooks → submit, in order,
(a) local candidates that passed the CV gate, (b) public notebooks whose title claims beat the best seen,
(c) knob moves that pass the replay gate (+0.002, P > 0.8), (d) the plan's board ablations. A version is promoted only if
its public score beats the floor (knob moves: floor + 0.002).

### Markdown cell 5

### 4.1 Parent pipeline (credited): Name That LLM | GLM Queue Ramp + Train-Audited Quote Masks

The 0.730 GLM Queue Ramp pipeline ([mathleteutd v8](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086), reproduced in *NTL Kiro Reproduction + Residual after GLM*) with **one change in the decision layer**: a second typographic mask pass for quote conventions that the 2,699 train passages never break. Every reader, the GLM likelihood stage, the ramp, the sibling residual, sibling odds and the three published masks are byte-identical to the 0.730 source.

> **Inputs (changed 2026-12-01).** The three `jamesliebel/*-mirror` GLM segment datasets had their files withdrawn on 2026-11-30, so the 0.730 source now stops at its input check (`Missing Kaggle sources: ['jamesliebel/glm53-flash-iq3xxs-segs-mirror']`). They were byte copies of jinghengwu's originals, which are still public with the same file names. Attach these three instead (Add Input → Datasets): **`jinghengwu/ntl-flash-iq3xxs-segs`**, **`jinghengwu/ntl-glm53-iq3xxs-segs-a`**, **`jinghengwu/ntl-glm53-iq3xxs-segs-b`**, and remove the three mirrors. The input checks (cells 3–5) name the originals, and cell 3 now also counts the segment files (6 Flash + 19 GLM-5.3) at commit time, so an empty or withdrawn dataset fails the quick commit instead of the scoring run. The GLM stage finds the segments by file name, so it is unchanged.

### Why only the decision layer

The public ablations (goodpjw2008, *Paired LB Ablations*) show the same code moving by ±0.002 between runs, a public split of about 1,600 passages, and four of four train-replay wins landing lower on the board, three of them on the GLM-read rows. A change that is worth +0.001 to +0.002 has to be deterministic, has to touch few rows, and has to be right on almost every row it touches. Hard typographic masks are the one family of tricks that meets all three: they cost nothing on the GPU budget, they never change a passage whose text does not carry the marker, and when the cell is empty in train their out-of-fold error is zero.

### The audit behind the new masks

Per model, number of train passages (of 150) containing the marker:

| marker | gpt-5.5 | luna | sol | terra | astra | gem-3.1 | gem-3.6 | gem-3.7 | gem-3.8 | claude ×5 | glm ×2 | kimi | qwen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| curly ’ ‘ “ ” (published) | 70 | 82 | 87 | 72 | 73 | 9 | 29 | 46 | 39 | **0** | **0** | 56 | 44 |
| straight ' or " (**new**) | 18 | 1 | **0** | 8 | 13 | 19 | 35 | 21 | 17 | 489 | 193 | 35 | 18 |
| straight " (**new**) | 2 | **0** | **0** | **0** | **0** | 4 | 4 | 0 | 1 | 64 | 32 | 2 | 0 |
| curly “ ” (**new**) | 14 | 16 | 22 | 12 | 11 | **0** | **0** | **0** | 3 | 0 | 0 | 14 | 1 |

* **GPT-5.6 typesets its own quotes.** gpt-5.6-sol never emits an ASCII `'` or `"` (0 of its 87 quote-bearing passages). gpt-5.6-terra and gpt-6-astra keep ASCII apostrophes for some possessives but never an ASCII double quote; the whole OpenAI family has 2 ASCII `"` passages in 750, both gpt-5.5.
* **Luna is left out of the apostrophe mask, kept in the double-quote mask.** It has one ASCII apostrophe in 150 (a possessive) and no ASCII double quote. In a replay of the last cell on train with stand-in readers (12 runs, 0.45 to 0.74 balanced accuracy) a luna apostrophe mask moved 53 answers for 1 fix and 5 losses, while the sol mask moved 49 for 22 fixes and 0 losses. Without luna in the double-quote mask, passages called astra slid to luna instead of gpt-5.5, so luna stays there (an exact zero).
* **Gemini 3.1–3.7 quote with ASCII `"`.** No curly double quote in 450 passages; only 3.8-flash (3 of 150) uses them, so it keeps its slot.
* **Out-of-fold check.** Mining zero cells on four fifths of the prompts and counting violations on the held-out fifth (20 × 5 prompt-grouped folds), every new cell has 0 held-out violations, like the published spaced-em-dash and curly-quote cells. Every new cell is an exact zero in train; the only non-zero cell in use anywhere is the published `em dash → not Gemini` (1 of 600, gemini-3.7).

### What the new pass does (`quote_masks.py`)

1. **Re-audits** each new mask on `train.csv` at run time and switches it off if a banned model shows the marker even once.
2. Only for an answer whose model a fired mask bans, moves it to the best allowed model under the same posterior the published pass uses (the GLM posterior on the GLM-read rows, the residual posterior elsewhere), **masking the published classes at the same time**, so a fix can never land on a published violation.
3. Leaves the answers untouched if it would move more than 2 % of them (the audit expects a handful), or if anything in the pass raises.

### What was considered and left out, with the reason

* **Class balancing at the end.** For balanced accuracy, balancing only removes a training-prior bias (GoPain's simulation in *Test-time prompt grouping*); the stack already balances partially (Sinkhorn 0.30, 35 % uniform target) before the GLM stage, and the public/private model mix is uneven.
* **Stronger test-time prompt grouping / one-per-model assignment.** The hidden test has one or two answers per prompt; grouping that wins +0.10 in train-layout CV is flat or negative on the board (Daniel Andres Miranda, Karthikeya Thatipamula threads).
* **Re-ordering the GLM queue to skip curly-quote passages.** Correct in principle (GLM never writes curly quotes, so the published mask overrides those reads anyway), but it shifts which rows get the 30–40 % ramp, and every GLM-row change measured so far moved the board the wrong way.
* **Gemini 3.7 → 3.8 relabelling.** Dropping or relabelling post-deprecation 3.7 rows lowered 3.7 recall in grouped CV (Anelie, GoPain); the labels are genuine.

### Measured effect

Replaying the whole last cell (residual, sibling odds, published masks, then the new pass) on the 2,699 train passages with prompt-grouped stand-in readers (13 runs, 0.33 to 0.74 balanced accuracy) and a stand-in GLM stage: the new pass moves 3 to 11 answers (0.1–0.4 %), almost all `gpt-5.6-sol` or `gpt-6-astra` answers on passages with ASCII quotes. It never lost an answer in any run, and the gain was +0.0000 to +0.0015 (about +0.0005 at 0.72–0.74, more for weaker readers, which make more of these mistakes). Expect a small, one-sided gain that sits inside the ±0.002 run-to-run spread of the public board, so judge it over more than one submission. The replay uses masks mined on the same train passages; the out-of-fold mining check above is what says the zero cells hold on unseen prompts.

The quick commit takes the source's CPU preview path and additionally runs the mask audit, a train replay of the new pass (given the true labels it must move nothing) and a synthetic passage that it must move. The Kaggle scoring rerun computes the full ensemble.

### Markdown cell 6

#### Name That LLM | GLM Queue Ramp from Alpha 0.50

**What this is:** [dennis6886's GLM queue calibration](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return) (the 0.727 line with the 3-way log-odds share ramped from 0.35 to 0.45 at the end of the likelihood queue), run as published except:

| | base | this notebook |
|---|---|---|
| 3-way GLM log-odds share, first 30 % of the queue | 0.35 | **0.50** |
| the same at the end of the queue (30-40 %) | ramps to 0.45 | **ramps to 0.60** |

**Why:** the share of the 3-way GLM-5.3 / Flash / other log-odds has gained at every step on the public board (0.50 scored 0.728 on [lightningv08's 0.727](https://www.kaggle.com/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds)). Here dennis6886's ramp starts from that 0.50 instead of 0.35 and keeps its own +0.10 at the tail.

**How it works, in one line:** an ensemble of readers ranks the 18 models for every passage, two GLM models score the words of the passages that look like GLM's, and a last stage settles close calls between sibling models.

**Score noise:** the same code moves by about 0.001-0.003 from run to run.

**Credits:** lightningv08 (this pipeline, the Qwen3.8-27B GSQ reader and its artifacts), lumibee (the PB-115 likelihood head and its [public features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)), [ranjeet258](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) (Sibling Odds), dennis6886 (guarded fable return, the queue calibration), [estopadilla](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) (GLM likelihood stage, user prefix), and every author in the list at the end. GPU T4 x2, internet off; a saved version takes the short path, the scoring run executes everything.

### Markdown cell 41

## 5. Results

### 5.1 Board history of this notebook (official public scores)

| version | change | public |
|---|---|---|
| v1 | byte copy of the queue-ramp lineage (mathleteutd V8, 0.730 title): alpha 0.50 rising to 0.60 over queue 30-40 %, 3-way GLM odds from the 18- | **0.728** |
| (other kernel) | quad PB115 head (LR + LDA + 5 LGB + 2 SVC) on v1 | 0.725 |
| (other kernel) | ozertuu residual sibling gating + quad head, byte copy | 0.725 |
| v3 | public merge: byte copy of kozykappa/0-731-exp-glm-ramp-train-audited-quote-masks (title claims 0.731) | **0.729** (new floor) |
| v4 | public merge: byte copy of amanatar/0-731-upgraded-sota-forensic-cv-diagnostics (title claims 0.731) | 0.723 |
| v5 | public merge: byte copy of kouxiang/ntl-r47b-bill123987-0-731-native-first-collision (title claims 0.731) | 0.721 |
| v9 | PB115 GLM head fitted on train + 5,705 GLM-scored open-pool rows (w 0.5, class-balanced); CV 3-way ll -0.0103 [-0.0160, -0.0049], GLM recall | 0.723 |
| v10 | alpha 0.50 -> 0.55 (one-step move around the floor) | 0.727 |
| this version | ablation (D5): published + quote typographic masks off; not a floor candidate | pending |

### 5.2 The plan, step by step (prompt-grouped OOF replay, n = 2699)

**D1: sibling confusion baseline.** At Δ < 0.32 the same-family hard pool holds 592 rows
(118 per fold, inside the plan's 50-200 band, so the rule keeps Δ = 0.32). By family:
gemini 207, gpt 181, glm 120, claude 84. Accuracy on the pool is 0.431 for the
readers and 0.505 for the floor. 61% of the floor's remaining errors are
within-family.

| sibling pair | pair acc. readers | pair acc. floor | floor recall A / B | A→B / B→A errors | pair rows in pool |
|---|---|---|---|---|---|
| gemini-3.7-flash vs gemini-3.8-flash | 0.648 | 0.642 | 0.507 / 0.593 | 45 / 47 | 142 |
| gpt-5.6-sol vs gpt-5.6-terra | 0.811 | 0.806 | 0.513 / 0.653 | 24 / 18 | 92 |
| glm-5.3 vs glm-5.3-flash | 0.568 | 0.996 | 0.78 / 0.813 | 0 / 1 | 100 |
| claude-fable-5 vs claude-opus-4-6 | 0.945 | 0.946 | 0.456 / 0.833 | 7 / 4 | 48 |

*Pair accuracy* = accuracy among rows that are truly A or B and predicted as A or B.

**D2: typography as a family filter.** Removing all masks changes 2 of 2699 answers and
moves balanced accuracy by +0.0004 [+0.0000, +0.0011] (removed minus kept). The largest per-class recall loss from masking is 0.7 pp
(gemini-3.7-flash), under the 5 pp rule, so the masks stay hard. The feature-input variant
(log-penalty λ chosen on the other folds, λ ∈ {0.5 … 8}) gives +0.0004 [+0.0000, +0.0011] against hard masks. Out of fold, true labels
break a mask 1 time(s) ({'gemini-3.7-flash': 1}). The readers have
already learned the invariants, so on train text the masks have almost nothing left to fix. Their value can only show
on test text where the readers break a rule, which is what the D5 board ablation measures.

**D3: token likelihood correction.** The GLM stage changes 281 answers: 164 fixed, 30 broken,
+0.0496 [+0.0411, +0.0585] balanced accuracy. It makes 56.2 flips per fold (90 inside the D1 pool).
The plan's flip rule says "raise tau (floor flips > 30 per fold)", but raising the likelihood-gap threshold τ only removes correct flips
(τ = 2 costs -0.0063). The metric overrides the heuristic.

| variant (vs floor) | Δ bacc [95% CI] | P(Δ>0) | rows changed | gate |
|---|---|---|---|---|
| select=delta thr=0.32 | -0.0308 [-0.0396, -0.0219] | 0.0 | 239 | fail |
| select=delta_glm thr=0.32 | -0.0344 [-0.0430, -0.0263] | 0.0 | 218 | fail |
| select=union thr=0.32 | +0.0015 [-0.0030, +0.0063] | 0.714 | 48 | fail |
| fable as 4th GLM-odds outcome | +0.0004 [-0.0030, +0.0037] | 0.6 | 38 | fail |
| tau=0.0 | +0.0000 [+0.0000, +0.0000] | 0.0 | 1 | fail |
| tau=0.25 | +0.0000 [-0.0015, +0.0015] | 0.525 | 5 | fail |
| tau=0.5 | +0.0008 [-0.0015, +0.0030] | 0.739 | 12 | fail |
| tau=1.0 | +0.0004 [-0.0030, +0.0037] | 0.599 | 30 | fail |
| tau=2.0 | -0.0063 [-0.0115, -0.0011] | 0.009 | 92 | fail |

Δ-gated selection (the plan's "only run on Δ < 0.32") *loses* about 0.03. The PB115 head is only informative where GLM mass is high,
and the queue by GLM mass already finds those rows. Adding the Δ pool to the queue (union) is +0.0015, below the gate.

**D4: sibling-specific binary classifiers** (char 2-5 TF-IDF + typography; PB115 features for the GLM pair; fit on
the other folds; applied where the floor answers inside the pair):

| pair | floor pair acc. | binary pair acc. | gain (pp) | overall Δ [95% CI] | rule |
|---|---|---|---|---|---|
| gemini-3.7-flash vs gemini-3.8-flash | 0.642 | 0.556 | -8.6 | -0.0081 [-0.0144, -0.0015] | drop |
| gpt-5.6-sol vs gpt-5.6-terra | 0.806 | 0.571 | -23.5 | -0.0189 [-0.0248, -0.0130] | drop |
| glm-5.3 vs glm-5.3-flash | 0.996 | 0.992 | -0.4 | -0.0004 [-0.0011, +0.0000] | drop |
| claude-fable-5 vs claude-opus-4-6 | 0.946 | 0.755 | -19.1 | -0.0145 [-0.0193, -0.0100] | drop |

All pairs together: -0.0419 [-0.0515, -0.0319]. No binary head passes D4.

### Markdown cell 42

## 6. Error analysis

The floor replay makes 824 errors on 2699 passages, and 61% of them stay
inside the true family. Largest within-family confusions (true → predicted, OOF counts):

| true | predicted | errors |
|---|---|---|
| gemini-3.8-flash | gemini-3.7-flash | 47 |
| gemini-3.7-flash | gemini-3.8-flash | 45 |
| gpt-5.6-sol | gpt-5.6-terra | 24 |
| gpt-5.6-sol | gpt-5.6-luna | 24 |
| gemini-3.7-flash | gemini-3.6-flash | 22 |
| gpt-5.6-terra | gpt-5.6-sol | 18 |
| gpt-5.5 | gpt-5.6-terra | 16 |
| gpt-5.6-luna | gpt-5.6-terra | 15 |

* **Gemini Flash generations (3.6 / 3.7 / 3.8)** are the largest error mass. Pair accuracy for 3.7 vs 3.8 is
  0.642, and the GLM stage leaves it unchanged
  because neither model's weights are available to score likelihood.
* **The GPT-5.6 trio (sol / terra / luna)** is second. gpt-5.6-sol's errors go to gpt-5.6-terra (24), gpt-5.6-luna (24), gpt-5.5 (10).
* **GLM-5.3 vs Flash is solved inside the pair** (pair accuracy 0.996).
  What remains for GLM is recall lost to *other* families
  (recall 0.78 / 0.813):
  glm-5.3 errors go to claude-fable-5 (12), claude-opus-5 (9), claude-opus-4-6 (4); glm-5.3-flash errors to claude-fable-5 (8), claude-opus-4-8 (5), claude-sonnet-5 (4).
* **Claude Fable 5** recall is 0.456. Its errors go to glm-5.3 (21), glm-5.3-flash (21), claude-opus-4-8 (11).
  **Fable ↔ GLM is the largest cross-family confusion.** It comes from the readers: without the GLM stage,
  48 Fable passages are called GLM and 42 GLM passages Fable.
  The GLM stage cuts GLM → Fable to 20 but leaves Fable → GLM at
  42. The stage separates the two GLM models well, but its 3-way odds term
  (glm-5.3 / Flash / everything else, weight alpha 0.50) puts Fable in "everything else" with 16 other labels.

### Markdown cell 43

## 7. Explainability: character, token and word level

**Question.** Where in the text does the sibling signal sit? For each pair we fit the same binary logistic probe on three
granularities, out of fold. *Character*: char 1-4 grams including spaces, dashes and quotes. *Token*: Qwen3 BPE
tokens and token bigrams. *Word*: lower-cased words and word bigrams.

| pair | character | token | word | all three wrong | strongest token evidence for the second model |
|---|---|---|---|---|---|
| gemini-3.7-flash vs gemini-3.8-flash | 0.54 | 0.547 | 0.537 | 26% | ·demands (1.03), ·void|, (0.89), ·by (0.88), ·so (0.84) |
| gpt-5.6-sol vs gpt-5.6-terra | 0.567 | 0.583 | 0.57 | 25% | :|·a (1.29), ·a (1.07), ·be (1.02), ·small (0.97) |
| glm-5.3 vs glm-5.3-flash | 0.527 | 0.507 | 0.533 | 25% | ; (1.16), ,|·while (1.13), ·it|. (1.1), ·rather (1.04) |

**Reading.**
1. *Surface form carries almost no sibling signal.* All three granularities sit at 0.51-0.58 pair accuracy, against
   0.50 for chance. The three probes agree on 64-83% of their calls, and all three are wrong on about a quarter of
   the rows (column 5), far above the ~9% that independent probes at this accuracy would share. The GLM likelihood stage reaches 0.996 on the
   GLM pair from the same text. The signal is in *how probable each token is under the sibling's weights*, not in which
   tokens appear.
2. *Token level is marginally the best probe* on the GPT and Gemini pairs. That is consistent with tokenizer-level
   habits (subword splits, punctuation tokens), but the gain over character n-grams is within fold noise.
3. *The strongest probe features are ordinary words*, not punctuation or formatting. They mix content words ('stars',
   'void', 'distant', 'silent') with function words ('as', 'of the', 'rather than'). Content words follow the prompt, so a
   probe that looks sharp under random CV collapses under prompt-grouped CV.
4. *Attribution strips* (Section 8, Figures 5-7) colour each character by the probe's evidence. Red marks evidence for
   the second model of the pair, blue for the first. The evidence is diffuse and alternates within words: there is no
   localized "tell". The token strip shows the same for whole tokens, and the word strip for words. The GLM stage
   cannot be drawn this way on CPU: it needs the GLM-5.3 weights. Its 115 token features enter the PB115 head: per-token log-probability mean, spread, quantiles and minimum;
   entropy, top-1 and log-rank statistics; head-32 and tail-32 token means; high- and low-entropy token subsets; and the
   Flash-minus-GLM-5.3 difference of each.

### Markdown cell 44

## 8. Visualizations

### Markdown cell 45

**Figure 1. Floor replay confusion matrix (row-normalised, OOF). Blocks along the diagonal are the vendor families.**

### Markdown cell 47

**Figure 2. D1: same-family hard-pool size per validation fold as a function of the top-2 gap threshold.**

### Markdown cell 49

**Figure 3. D3: sibling recall with and without the GLM likelihood stage.**

### Markdown cell 51

**Figure 4. Section 7: OOF pair accuracy of character, token and word probes.**

### Markdown cell 53

**Figure 5. Attribution strips for one passage of gemini-3.7-flash vs gemini-3.8-flash that the floor replay misassigns (true gemini-3.7-flash, replay gemini-3.8-flash).**

### Markdown cell 55

**Figure 6. Attribution strips for one passage of gpt-5.6-sol vs gpt-5.6-terra that the floor replay misassigns (true gpt-5.6-sol, replay gpt-5.6-terra).**

### Markdown cell 57

**Figure 7. Attribution strips for one passage of glm-5.3 vs glm-5.3-flash that the floor replay misassigns (true glm-5.3-flash, replay glm-5.3).**

### Markdown cell 59

**Figure 8. D5: contribution of each component (floor minus ablated), 95% prompt-bootstrap interval; grey band = ±0.002 noise.**

### Markdown cell 61

## 9. Ablation study

Each row removes one component from the full floor and reports the floor's balanced accuracy minus the ablated
pipeline's (positive = the component helps), on the OOF replay. The last column is the board score of the same ablation
as a separate version of this notebook (floor 0.729). The board is the only place the masks can show an effect,
because on train text the readers already obey them.

| component removed | contribution [95% CI] | rows changed | D5 verdict (offline) | board score |
|---|---|---|---|---|
| GLM likelihood stage (cover 0) | +0.0496 [+0.0411, +0.0585] | 281 | retain (> 0.003) | queued |
| sibling residual | -0.0011 [-0.0033, +0.0011] | 12 | noise (|d| <= 0.002) | queued |
| sibling odds | -0.0000 [-0.0022, +0.0026] | 15 | noise (|d| <= 0.002) | not submitted |
| published masks | -0.0004 [-0.0011, +0.0000] | 1 | noise (|d| <= 0.002) | not submitted |
| quote masks | +0.0000 [+0.0000, +0.0000] | 1 | noise (|d| <= 0.002) | not submitted |
| all typographic masks | -0.0004 [-0.0011, +0.0000] | 2 | noise (|d| <= 0.002) | queued |
| Sinkhorn (0.30 -> 0) | +0.0022 [-0.0007, +0.0048] | 19 | weak | not submitted |

**Reading.** The GLM likelihood stage carries the pipeline's sibling performance. Sinkhorn adds a small amount. The
sibling residual, sibling odds and both mask passes are inside ±0.002 locally. They are kept in the floor because they
are in the reproduced 0.729 lineage, and the board ablations decide whether they stay.

### Markdown cell 62

## 10. Conclusion

The plan's core principle holds, and the measurements sharpen it. Token likelihood under a sibling's *own* weights separates
GLM-5.3 from its Flash almost perfectly (0.568 → 0.996). Surface features at
every granularity stay near chance, and binary sibling heads built on them lose on every pair. Typographic invariants do
not separate siblings. On train text they also add almost nothing, because the readers have already learned them. The
plan's operational heuristics (Δ-gated selection, the flip-count band) do not transfer as written: the GLM queue by
model mass beats Δ gating by about 0.03. What remains is the Gemini Flash and GPT-5.6 sibling sets, where no open sibling
weights exist. Progress there needs a likelihood proxy that tracks those models' token distributions, not more features.

### Markdown cell 63

## 11. Next steps

Generated each day from the study's decision rules, the board and the public review:

1. D5 board ablations still to score: GLM likelihood stage (cover 0), all typographic masks, sibling residual. A component whose board ablation moves ≤ 0.002 is marked noise. It is removed from the floor only if removing it also scores ≥ floor.
2. Union selection (GLM-mass queue + Δ pool) is positive but below the gate. Re-test when the floor or the readers change, since it needs more GLM reads within the 9 h budget.
3. Review the public lever 'ATLAS stage' (josephadamski91/teach-the-model-10-atlas, omerfarukmerey/0-663-0-660-v31-atlas-20). Replay it before any submission.
4. Fable → GLM (42 OOF errors after the GLM stage). Tested in this study: Fable as a 4th outcome of the GLM odds term gives +0.0004 (13 fixed, 12 broken), so it is closed. GLM likelihood does not carry the Fable signal. A Fable-side likelihood (an open model close to Fable's style, scored like the GLM stage) is the remaining route.
5. Gemini 3.7 vs 3.8 Flash and the GPT-5.6 trio need a likelihood proxy. Candidate: per-label generative LoRA adapters on an open base, trained on each label's pool passages, giving 18 likelihood-ratio features (queued as genlora18; gate: nested OOF gain with ≥ 3 of 5 folds up).
6. Closed, do not reopen without new evidence: binary sibling heads (D4, this study and two earlier gates), Δ-gated GLM selection, likelihood-gap τ > 0.5, frozen encoder members, typography GBMs, per-prompt Hungarian assignment.

### Markdown cell 64

## Credits and sources

**mathleteutd** combined LumiBee’s 40% coverage PB115 pipeline with RanJeet Gupta’s Sibling Odds decision. I use the exact version that scored 0.725. [Scored V12](https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199)

**goodpjw** measured the GLM timings used by the coverage calculation in that version.

**Lumibee** published the paired 115-feature training data, the logistic regression and LightGBM probability blend, and the three-way GLM calibration used here. [Scored hybrid V1](https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187) · [Token features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

**Zayd (zayd88903)** published the scored Sibling Odds reference. [Version 1](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm?scriptVersionId=373020342). **RanJeet Gupta** introduced its sibling-odds decision rule. The trained GSQ3 head and adapter are available in [my inference artifacts](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/versions/23).

**RanJeet Gupta** introduced the within-family correction used in the final decisions. [Sibling Odds V1](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350). His notebook credits **Areeb Ali**’s [guarded-Fable implementation](https://www.kaggle.com/code/areebbb/0-719-preserve-glm-to-fable-corrections).

**dennis6886** introduced the guarded Fable return in the Sibling Odds reference. [Scored V1](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=372174726) · [Earlier gate](https://www.kaggle.com/code/dennis6886/glm-256-and-a-fable-return-gate)

**prvsiyan** proposed the prompt-shaped user turn. **José Padilla (estopadilla)** evaluated the prefix variants and published the fitted likelihood classifiers. [José’s baseline](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) · [GLM head training](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)


### Ensemble lineage and inference


- **Alex Chilton** assembled the public attachments and reproduced the [scored 0.701 Apex release](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed?scriptVersionId=370092394). His [Llama 3.1 checkpoint attachment](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) provides the original Meta base used by the Llama reader.
- **LumiBee** supplied the [Apex v44 sibling residual and typographic rules](https://www.kaggle.com/code/lumibee/ntl-kiro-v44-apex-grandmaster). The residual adjusts relative scores among models in the same family while preserving their total probability.
- **Ertuğrul Özer (`ozertuu`)** developed the Apex ensemble line. **`lbjyang`** made the [0.684 public mirror](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror). **`feiyu26`** combined that stack with the likelihood stage in the [0.696 graft](https://www.kaggle.com/code/feiyu26/ntl-0684-v1-graft?scriptVersionId=369151207), and **Areeb Ali** reproduced that graft with [input and mount-order checks](https://www.kaggle.com/code/areebbb/0-696-this-actually-works?scriptVersionId=369569661).
- **José Padilla (`estopadilla`)** built [the GLM likelihood stage and its runner](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) and [trained the likelihood classifier](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train). **`jamesliebel`** published the [GLM-5.3 segment A](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror), [segment B](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror) and [Flash segments](https://www.kaggle.com/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror). The base model is from [Z.ai](https://huggingface.co/zai-org) and the runner uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).

### Trained readers and data

- **CHEN Han (`concyclics`)** developed the [multi-depth Qwen3-Embedding-8B expert](https://www.kaggle.com/code/concyclics/0-679?scriptVersionId=365653660) and supplied its five trained fold states.
- **Dhruv Tibarewal** supplied the [Qwen and Llama L24 adapters](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5), [matched-text pool](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean), and [offline wheels](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-offline-wheels).
- **Nuri Dudak** supplied the [Qwen3-14B v4 adapters](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4). **Nishant Dahal** released [two-stage LoRA weights](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora). **`vnton37nguyn`** trained the [Qwen2.5 in-style adapter](https://www.kaggle.com/code/vnton37nguyn/ntl-train-lora-qwen25-instyle).
- **Lucas Boesen** supplied the [encoder extraction notebook and encoder outputs](https://www.kaggle.com/code/lucasboesen/name-that-llm-extract-encoders2). **`crtproduction`** published the [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) and the flags identifying passages regenerated from or close to training prompts.
- [Qwen base models and tokenizers](https://www.kaggle.com/organizations/qwen-lm) are from the Qwen team. Adapter, corpus, checkpoint and library licenses remain with their respective releases. [Competition data and citation](https://www.kaggle.com/competitions/name-that-llm/data).


### Discussion threads used for this version

- **Masood Ahmed**, *What the punctuation already tells you about the 18 models*: the lab-level quote and em-dash table, and the warning that train rules can break on other data (here the masks are re-audited on the host's own train, which shares the test's generation pipeline).
- **HALX2158** (same thread): Gemini em-dash rates on host data vs proxy data.
- **GoPain**, *Test-time prompt grouping: simulation vs. LB* and *Gemini-3.7 Flash requests routed to Gemini-3.8 Flash*: why end-of-pipeline balancing and grouping were left alone, and why the 3.7 labels are genuine.
- **Anelie** (same thread): grouped-CV test of dropping / relabelling post-deprecation 3.7 rows.
- **Daniel Andres Miranda**, *Notes from our runs*: grouping and Sinkhorn that did not transfer, the spaced-em-dash rule check.
- **suyuchuan** and **Anelie**, *Will the winner just be whoever can get the most extra training data?*: sibling-pair error structure.
- **goodpjw2008**, *Paired LB Ablations*: same-code noise (±0.002) and the paired-noise estimate that set the bar for this change.


## 0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb

Notebook SHA-256: `02e7e4841e3c1c54565166a5f1db0ee102552a6ec7a0af4eda335067228b6b95`

### Markdown cell 0

**Ours (tie-break, cl6 + cl5):** the stack unchanged; at the start cl6 Llama-3.2-3B (5 folds, GPU 0) and cl5 Llama-3B / OLMo-1B / SmolLM2 / Qwen3-4B (5 folds each, GPU 1) run in the background (killed at 40 min, whatever finished is used); after the last step only sibling ties are broken (claude/gpt/gemini, gap < 0.3, our prob >= 0.7; our model = 0.5 cl6 + 0.5 cl5), never GLM / V1 rows. Attach also: the outputs of `name-that-llm-cl6-llama3b-lora24-tpu`, `name-that-llm-cl5-selected-tpu`, `name-that-llm-cl5-bases-cpu`.

# Baseline control | 0.730 GLM Queue Ramp, inputs swapped

This is the 0.730 GLM Queue Ramp code **unchanged**, except for the input checks (cells 3–5): the withdrawn `jamesliebel/*-mirror` GLM segment datasets are replaced by jinghengwu's originals, which hold the same files, and cell 3 also counts the segment files (6 Flash + 19 GLM-5.3). It has no quote masks, so it is the control for *GLM Ramp + Train-Audited Quote Masks* (0.729 on its first run).

Attach `jinghengwu/ntl-flash-iq3xxs-segs`, `jinghengwu/ntl-glm53-iq3xxs-segs-a` and `jinghengwu/ntl-glm53-iq3xxs-segs-b`, and remove the three mirrors.

---

# GLM Queue Ramp | Public Reproduction

[Public source by mathleteutd, v8](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086), listed at **0.730** on the public board. The ramp was introduced by [dennis6886](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return). The source notebook retains its original acknowledgements and links for PB115, the two GLM scorers and the reader ensemble.

The GLM likelihood stage has a 40% coverage cap and an 8.8-hour deadline measured from the start of inference. The marginal GLM blend share starts at 0.50 and rises toward 0.60 between the 30th and 40th percentiles of the full ranking. The end of scoring records the actual coverage, the number of rows affected by the ramp and the largest applied blend share. The quick commit checks mounts and runs the source CPU preview. The Kaggle scoring rerun computes the full ensemble.

The adaptation keeps the original mass ordering, scoring weights and final decision code. The additions check the pins before the preview and record the effective queue coverage on the scoring rerun.

### Markdown cell 1

### Name That LLM — our pipeline (4 notebooks)
| step | notebook | what it does |
|---|---|---|
| 1 | [Pool](https://www.kaggle.com/code/aikhmelnytskyy/name-that-llm-build-pool-publicv2) | builds the training pool from public datasets (cleaning, de-duplication, near-duplicates, source quality, adversarial weights) |
| 2 | [cl5 training (TPU)](https://www.kaggle.com/code/aikhmelnytskyy/name-that-llm-cl5-selected-tpu-public) | 5 small one-stage classifiers (Llama-3.2-3B, OLMo-2-1B, Granite-3.3-2B, SmolLM2-1.7B, Qwen3-4B), 5 folds each |
| 3 | [cl6 training (TPU)](https://www.kaggle.com/code/aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public) | Llama-3.2-3B with the LoRA24 recipe (multi-depth pooling, plain + centred heads, pool → competition), 5 folds |
| 4 | [Inference, LB 0.730](https://www.kaggle.com/code/aikhmelnytskyy/0-730-glm-queue-ramp-tiebreak-cl6-cl5) | the public 0.730 stack, unchanged inside + our models break sibling ties at the end |

**Steps 1–3 are optional.** The inference (step 4) runs on its own: the trained weights and the cut bases are published as datasets (see its inputs). The pool and training notebooks are there to show how the weights were made and to let you build your own variants — another base model, other layers, another pool — and plug them into the same tie-break.

### Markdown cell 2

# Name That LLM | GLM Queue Ramp from Alpha 0.50

**What this is:** [dennis6886's GLM queue calibration](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return) (the 0.727 line with the 3-way log-odds share ramped from 0.35 to 0.45 at the end of the likelihood queue), run as published except:

| | base | this notebook |
|---|---|---|
| 3-way GLM log-odds share, first 30 % of the queue | 0.35 | **0.50** |
| the same at the end of the queue (30-40 %) | ramps to 0.45 | **ramps to 0.60** |

**Why:** the share of the 3-way GLM-5.3 / Flash / other log-odds has gained at every step on the public board (0.50 scored 0.728 on [lightningv08's 0.727](https://www.kaggle.com/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds)). Here dennis6886's ramp starts from that 0.50 instead of 0.35 and keeps its own +0.10 at the tail.

**How it works, in one line:** an ensemble of readers ranks the 18 models for every passage, two GLM models score the words of the passages that look like GLM's, and a last stage settles close calls between sibling models.

**Score noise:** the same code moves by about 0.001-0.003 from run to run.

**Credits:** lightningv08 (this pipeline, the Qwen3.8-27B GSQ reader and its artifacts), lumibee (the PB-115 likelihood head and its [public features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)), [ranjeet258](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) (Sibling Odds), dennis6886 (guarded fable return, the queue calibration), [estopadilla](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) (GLM likelihood stage, user prefix), and every author in the list at the end. GPU T4 x2, internet off; a saved version takes the short path, the scoring run executes everything.

### Markdown cell 40

## Credits and sources

**mathleteutd** combined LumiBee’s 40% coverage PB115 pipeline with RanJeet Gupta’s Sibling Odds decision. I use the exact version that scored 0.725. [Scored V12](https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199)

**goodpjw** measured the GLM timings used by the coverage calculation in that version.

**Lumibee** published the paired 115-feature training data, the logistic regression and LightGBM probability blend, and the three-way GLM calibration used here. [Scored hybrid V1](https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187) · [Token features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

**Zayd (zayd88903)** published the scored Sibling Odds reference. [Version 1](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm?scriptVersionId=373020342). **RanJeet Gupta** introduced its sibling-odds decision rule. The trained GSQ3 head and adapter are available in [my inference artifacts](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/versions/23).

**RanJeet Gupta** introduced the within-family correction used in the final decisions. [Sibling Odds V1](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350). His notebook credits **Areeb Ali**’s [guarded-Fable implementation](https://www.kaggle.com/code/areebbb/0-719-preserve-glm-to-fable-corrections).

**dennis6886** introduced the guarded Fable return in the Sibling Odds reference. [Scored V1](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=372174726) · [Earlier gate](https://www.kaggle.com/code/dennis6886/glm-256-and-a-fable-return-gate)

**prvsiyan** proposed the prompt-shaped user turn. **José Padilla (estopadilla)** evaluated the prefix variants and published the fitted likelihood classifiers. [José’s baseline](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) · [GLM head training](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)


### Ensemble lineage and inference


- **Alex Chilton** assembled the public attachments and reproduced the [scored 0.701 Apex release](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed?scriptVersionId=370092394). His [Llama 3.1 checkpoint attachment](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) provides the original Meta base used by the Llama reader.
- **LumiBee** supplied the [Apex v44 sibling residual and typographic rules](https://www.kaggle.com/code/lumibee/ntl-kiro-v44-apex-grandmaster). The residual adjusts relative scores among models in the same family while preserving their total probability.
- **Ertuğrul Özer (`ozertuu`)** developed the Apex ensemble line. **`lbjyang`** made the [0.684 public mirror](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror). **`feiyu26`** combined that stack with the likelihood stage in the [0.696 graft](https://www.kaggle.com/code/feiyu26/ntl-0684-v1-graft?scriptVersionId=369151207), and **Areeb Ali** reproduced that graft with [input and mount-order checks](https://www.kaggle.com/code/areebbb/0-696-this-actually-works?scriptVersionId=369569661).
- **José Padilla (`estopadilla`)** built [the GLM likelihood stage and its runner](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) and [trained the likelihood classifier](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train). **`jamesliebel`** published the [GLM-5.3 segment A](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror), [segment B](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror) and [Flash segments](https://www.kaggle.com/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror). The base model is from [Z.ai](https://huggingface.co/zai-org) and the runner uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).

### Trained readers and data

- **CHEN Han (`concyclics`)** developed the [multi-depth Qwen3-Embedding-8B expert](https://www.kaggle.com/code/concyclics/0-679?scriptVersionId=365653660) and supplied its five trained fold states.
- **Dhruv Tibarewal** supplied the [Qwen and Llama L24 adapters](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5), [matched-text pool](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean), and [offline wheels](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-offline-wheels).
- **Nuri Dudak** supplied the [Qwen3-14B v4 adapters](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4). **Nishant Dahal** released [two-stage LoRA weights](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora). **`vnton37nguyn`** trained the [Qwen2.5 in-style adapter](https://www.kaggle.com/code/vnton37nguyn/ntl-train-lora-qwen25-instyle).
- **Lucas Boesen** supplied the [encoder extraction notebook and encoder outputs](https://www.kaggle.com/code/lucasboesen/name-that-llm-extract-encoders2). **`crtproduction`** published the [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) and the flags identifying passages regenerated from or close to training prompts.
- [Qwen base models and tokenizers](https://www.kaggle.com/organizations/qwen-lm) are from the Qwen team. Adapter, corpus, checkpoint and library licenses remain with their respective releases. [Competition data and citation](https://www.kaggle.com/competitions/name-that-llm/data).



## ntl-fork-amanatar-0731.ipynb

Notebook SHA-256: `fbe44cec41379e1b208604b5084aa0f61d49fae545fddedfefe79a5e13256639`

### Markdown cell 0

# Name That LLM (0.731+) | Guarded Bagged PB-115, Tanh/4 Ramp Damping & Train-Audited 5-Ban Quote Masks

> **A reproducible, transparent, community-first upgrade** built directly on top of `mathleteutd` V8 (`0.730`), `sultent` / `k3rn3l`'s train-audited quote-mask fork (`0.731`), `kchuang`'s H281/H282 ablations, `lightningv08`'s Qwen3.8-27B GSQ reader, `lumibee`'s PB-115 head, and `jinghengwu`'s active GLM segment datasets.

---

### Pipeline Architecture at a Glance

| Stage | Component | Design & Empirical Guardrail |
| :--- | :--- | :--- |
| **Stage 1: Multi-Backbone Readers** | 5x L24 LoRA + DeBERTa + GSQ-27B (`3.25%`) + Native Q8 (`40%`) | Centred author style, `group_sim >= 0.70`, Sinkhorn `0.30` toward `0.35`-uniform mix |
| **Stage 2: GLM Likelihood Queue (`40%` cover)** | `jinghengwu/ntl-*-iq3xxs-segs` + **Bagged PB-115 (`LRbag + 5xLGB`)** | Exact 115 features (`54 + 61`); bagged LR (`C=[0.015,0.025,0.050]`) + 5-seed LGB lowers 3-class & 18-class OOF log-loss |
| **Stage 2: Tail Calibration (`30–40%`)** | `alpha 0.50 -> 0.60` + **`tanh(/4)` disagreement damping** | Tapers tail ramp injection when 18-class PB-115 and 3-way marginal head sit on opposite sides of even GLM-vs-other odds |
| **Stage 3: Within-Family Attribution** | `fable_return` + Sibling Odds + **Tuned Residual (`strength=0.18`)** | Low-variance 52-feature stylometric residual (`C=0.03`); gains **`+0.0007` to `+0.0026` BA** across all Stage-1 strength regimes |
| **Stage 3: Deterministic Invariants** | 3 Published Em-Dash/Curly Masks + **5-Ban `straight_dq` Quote Masks** | Adds `gemini-3.7-flash` (`0/109`) & `qwen3.8-max` (`0/109`) on ASCII `"`, runtime self-audited on all 2,699 `train.csv` rows (`+0.0007..+0.0010` BA) |

---

### What We Audited & Explicitly Excluded (Saving You Wasted Submissions)

| Idea Tested | Outcome & Diagnostic Evidence | Why Excluded |
| :--- | :--- | :--- |
| **Expanding PB-115 to 219 features + CatBoost/XGB/ET (`cover=50%`)** | Scored `0.724` LB (`-0.006` vs `0.730`) | Overfits the 150 `train.csv` prompts and injects tail likelihood noise beyond `40%` cover |
| **High-dim `50k TF-IDF` Stage-3 Residual** | Scored `0.724` LB (`-0.006`) | Leaks/overfits topic & prompt vocabulary vs `pngy_residual`'s low-dim 52 stylometry features |
| **Blind Mutual-Neighbor Family Collision (`cut=0.12`)** | `+0.015` when all 18 models/prompt exist, **`-1` net loss** on 1-row/prompt stress test (`0.723–0.725` LB in V25/V26) | Hidden test prompt density is unverified; cross-prompt topic matches (`sim >= 0.12`) flip correct rows |
| **Curly-Free GLM Queue Reordering (`kozykappa`)** | `-0.0004` on Native OOF (`+0.0000` elsewhere) | Shifts which passages land in the `30–40%` ramp band without net Stage-3 gain |

---

### Quick Start for Community Forks
1. Keep **Save Version -> Quick Save** (`FAST_COMMIT=True`) to run the **Commit Diagnostic Dashboard** below (Typographic Zero-Cell Matrix + live 5-fold `StratifiedGroupKFold(prompt_id)` PB-115 benchmark + plots, `< 25s`).
2. Click **Submit** directly (`Save & Run All` or competition submit) — when `KAGGLE_IS_COMPETITION_RERUN` is active, the full Dual-T4 pipeline executes automatically with `jinghengwu`'s verified segment counts (`6` Flash + `19` GLM-5.3).


### Markdown cell 1

# Name That LLM | GLM Queue Ramp from Alpha 0.50

**What this is:** [dennis6886's GLM queue calibration](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return) (the 0.727 line with the 3-way log-odds share ramped from 0.35 to 0.45 at the end of the likelihood queue), run as published except:

| | base | this notebook |
|---|---|---|
| 3-way GLM log-odds share, first 30 % of the queue | 0.35 | **0.50** |
| the same at the end of the queue (30-40 %) | ramps to 0.45 | **ramps to 0.60** |

**Why:** the share of the 3-way GLM-5.3 / Flash / other log-odds has gained at every step on the public board (0.50 scored 0.728 on [lightningv08's 0.727](https://www.kaggle.com/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds)). Here dennis6886's ramp starts from that 0.50 instead of 0.35 and keeps its own +0.10 at the tail.

**How it works, in one line:** an ensemble of readers ranks the 18 models for every passage, two GLM models score the words of the passages that look like GLM's, and a last stage settles close calls between sibling models.

**Score noise:** the same code moves by about 0.001-0.003 from run to run.

**Credits:** lightningv08 (this pipeline, the Qwen3.8-27B GSQ reader and its artifacts), lumibee (the PB-115 likelihood head and its [public features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)), [ranjeet258](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) (Sibling Odds), dennis6886 (guarded fable return, the queue calibration), [estopadilla](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) (GLM likelihood stage, user prefix), and every author in the list at the end. GPU T4 x2, internet off; a saved version takes the short path, the scoring run executes everything.

### Markdown cell 36

## Credits and sources

**mathleteutd** combined LumiBee’s 40% coverage PB115 pipeline with RanJeet Gupta’s Sibling Odds decision. I use the exact version that scored 0.725. [Scored V12](https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199)

**goodpjw** measured the GLM timings used by the coverage calculation in that version.

**Lumibee** published the paired 115-feature training data, the logistic regression and LightGBM probability blend, and the three-way GLM calibration used here. [Scored hybrid V1](https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187) · [Token features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

**Zayd (zayd88903)** published the scored Sibling Odds reference. [Version 1](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm?scriptVersionId=373020342). **RanJeet Gupta** introduced its sibling-odds decision rule. The trained GSQ3 head and adapter are available in [my inference artifacts](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/versions/23).

**RanJeet Gupta** introduced the within-family correction used in the final decisions. [Sibling Odds V1](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350). His notebook credits **Areeb Ali**’s [guarded-Fable implementation](https://www.kaggle.com/code/areebbb/0-719-preserve-glm-to-fable-corrections).

**dennis6886** introduced the guarded Fable return in the Sibling Odds reference. [Scored V1](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=372174726) · [Earlier gate](https://www.kaggle.com/code/dennis6886/glm-256-and-a-fable-return-gate)

**prvsiyan** proposed the prompt-shaped user turn. **José Padilla (estopadilla)** evaluated the prefix variants and published the fitted likelihood classifiers. [José’s baseline](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) · [GLM head training](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)


### Ensemble lineage and inference


- **Alex Chilton** assembled the public attachments and reproduced the [scored 0.701 Apex release](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed?scriptVersionId=370092394). His [Llama 3.1 checkpoint attachment](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) provides the original Meta base used by the Llama reader.
- **LumiBee** supplied the [Apex v44 sibling residual and typographic rules](https://www.kaggle.com/code/lumibee/ntl-kiro-v44-apex-grandmaster). The residual adjusts relative scores among models in the same family while preserving their total probability.
- **Ertuğrul Özer (`ozertuu`)** developed the Apex ensemble line. **`lbjyang`** made the [0.684 public mirror](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror). **`feiyu26`** combined that stack with the likelihood stage in the [0.696 graft](https://www.kaggle.com/code/feiyu26/ntl-0684-v1-graft?scriptVersionId=369151207), and **Areeb Ali** reproduced that graft with [input and mount-order checks](https://www.kaggle.com/code/areebbb/0-696-this-actually-works?scriptVersionId=369569661).
- **José Padilla (`estopadilla`)** built [the GLM likelihood stage and its runner](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) and [trained the likelihood classifier](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train). **`jamesliebel`** published the [GLM-5.3 segment A](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror), [segment B](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror) and [Flash segments](https://www.kaggle.com/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror). The base model is from [Z.ai](https://huggingface.co/zai-org) and the runner uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).

### Trained readers and data

- **CHEN Han (`concyclics`)** developed the [multi-depth Qwen3-Embedding-8B expert](https://www.kaggle.com/code/concyclics/0-679?scriptVersionId=365653660) and supplied its five trained fold states.
- **Dhruv Tibarewal** supplied the [Qwen and Llama L24 adapters](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5), [matched-text pool](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean), and [offline wheels](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-offline-wheels).
- **Nuri Dudak** supplied the [Qwen3-14B v4 adapters](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4). **Nishant Dahal** released [two-stage LoRA weights](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora). **`vnton37nguyn`** trained the [Qwen2.5 in-style adapter](https://www.kaggle.com/code/vnton37nguyn/ntl-train-lora-qwen25-instyle).
- **Lucas Boesen** supplied the [encoder extraction notebook and encoder outputs](https://www.kaggle.com/code/lucasboesen/name-that-llm-extract-encoders2). **`crtproduction`** published the [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) and the flags identifying passages regenerated from or close to training prompts.
- [Qwen base models and tokenizers](https://www.kaggle.com/organizations/qwen-lm) are from the Qwen team. Adapter, corpus, checkpoint and library licenses remain with their respective releases. [Competition data and citation](https://www.kaggle.com/competitions/name-that-llm/data).


### Discussion threads used for this version

- **Masood Ahmed**, *What the punctuation already tells you about the 18 models*: the lab-level quote and em-dash table, and the warning that train rules can break on other data (here the masks are re-audited on the host's own train, which shares the test's generation pipeline).
- **HALX2158** (same thread): Gemini em-dash rates on host data vs proxy data.
- **GoPain**, *Test-time prompt grouping: simulation vs. LB* and *Gemini-3.7 Flash requests routed to Gemini-3.8 Flash*: why end-of-pipeline balancing and grouping were left alone, and why the 3.7 labels are genuine.
- **Anelie** (same thread): grouped-CV test of dropping / relabelling post-deprecation 3.7 rows.
- **Daniel Andres Miranda**, *Notes from our runs*: grouping and Sinkhorn that did not transfer, the spaced-em-dash rule check.
- **suyuchuan** and **Anelie**, *Will the winner just be whoever can get the most extra training data?*: sibling-pair error structure.
- **goodpjw2008**, *Paired LB Ablations*: same-code noise (±0.002) and the paired-noise estimate that set the bar for this change.

**Additional contributions integrated in this 0.731+ Community Diagnostics release:**
- **`sultent` & `k3rn3l`** (*NTL 0731 quote-mask queue ramp*) — introduced `quote_masks.py` (train-audited zero-violation quote convention masks) and updated the Stage-2 pipeline to **`jinghengwu`**'s active GLM-5.3 / Flash segments.
- **`kchuang`** (*H281 Dose 2 & H282 Agreement Damping*) — expanded `straight_dq` to 5 verified zero-cell bans (`gpt-5.6-luna`, `gpt-5.6-terra`, `gpt-6-astra`, `gemini-3.7-flash`, `qwen3.8-max`) and formulated the `tanh(/4)` tail ramp disagreement taper.



## 0-734-glm-ramp-class-tagged-gpt-sibling-lm.ipynb

Notebook SHA-256: `0c6fe281f1972afd988d93e9879a8220ab91952f11aba18a3a647970756cee87`

### Markdown cell 0

# 🏆 0.733 · GLM Likelihood Ramp + a Class-Tagged LM for the GPT Siblings 🧬

**Public LB 0.733.** This is the GLM queue-ramp stack of mathleteutd / dennis6886 / lightningv08 / lumibee / estopadilla
(and everyone credited at the end), with **two additions of ours**: an exact group rule, and a new **class-tagged
language-model reader** that re-decides between the four GPT-5.x siblings at the very end.

## 📊 Score

| Version | What changed | Public LB |
|---|---|---|
| GLM queue ramp from alpha 0.50 (base, our rerun) | – | 0.729 |
| + exact one-model-per-group joint for groups up to 5 texts | `n_exact` 3 → 5 in both group-posterior heads | 0.730 (reruns 0.729 / 0.728) |
| **+ class-tagged GPT sibling LM (this notebook)** | **one new last stage, everything else byte-identical** | **0.733** |

⚠️ One public score moves by about ±0.002 with identical code, so the gain over the 0.729 rerun centre is about
+0.004 and only just above that noise.

## 🧩 How a prediction is made

```
test.csv
  │
  ├─ 🗳️  readers ───────────── LoRA readers (Qwen3-14B / 8B, Llama-3.1-8B, Qwen2.5), encoders, TF-IDF heads,
  │                            GSQ Qwen-3.8-27B, ATLAS
  ├─ 👥 group terms ────────── texts that answer the same prompt are grouped (cosine ≥ .70); exact
  │                            one-model-per-group joint for groups of up to 5 texts            ← ours (n_exact 5)
  ├─ 🎯 native expert ──────── Qwen3-Embedding-8B, 5 folds, share 0.40, Sinkhorn balancing
  ├─ 🔬 GLM likelihood ─────── real GLM-5.3 + GLM-5.3-Flash read the 40 % most GLM-like texts
  │                            → PB-115 head, 3-way log-odds share ramped 0.50 → 0.60
  ├─ ⚖️  Sibling Odds ───────── within-family decisions, guarded Fable return
  └─ 🧬 class-tagged LM ────── texts answered gpt-5.5 / 5.6-luna / 5.6-sol / 5.6-terra are re-read by a
                               Qwen3-4B-Base LoRA under each of the four tags → re-pick among the four  ← ours (new)
```

## 🧬 What is new: a class-tagged LM for the GPT siblings

The four GPT-5.x siblings are among the costliest confusions of every public stack: the readers see that a text is GPT,
but not which version. Readers look at a text from the *outside*; the generator-side view (how likely is this text
*if* model X wrote it) only exists for open models (the GLM stage). This stage builds a cheap stand-in for the closed
GPT models:

- **The LM.** Qwen3-4B-Base + LoRA (r 16, all projections). Input: `Model: <class>\n` + the text (288 tokens). For each
  text it computes the text's log-likelihood under each of the four tags and is trained with a **discriminative loss**:
  cross-entropy over the four tag-conditioned likelihoods, so the true tag must explain the text best.
- **The data.** 8,690 complete four-way panels (34,760 texts) from 39 public community generation datasets: one prompt
  answered by all four GPT siblings inside the same dataset, so a tag can never stand for a source or a topic. Texts
  close to official train prompts were removed (prompt similarity or text cosine ≥ 0.3). The LM never saw an official text.
- **The head.** 54 tag-difference features of the per-token log-probs (no absolute likelihood level, no length) →
  multinomial logistic regression, fitted on the 600 official GPT train texts (prompt-grouped folds), on the same fp16
  reading the notebook does on T4.
- **The decision.** Only rows whose final answer is one of the four GPT classes are touched, and the family never
  changes: `argmax over the four of  log p_stack + 0.5 · log p_head`.

| Offline check (600 official GPT texts, prompt-grouped OOF) | Result |
|---|---|
| head alone, four-way balanced accuracy | 0.672 (stack 0.713) |
| stack + head (w 0.5), four-way | **+0.035** (CI90 +0.018 … +0.053), 35 rows fixed / 14 broken |
| the same as an 18-way gain | +0.0067 (CI90 +0.0033 … +0.0104) |

The same recipe for the five Claude classes and for Gemini 3.7 / 3.8 did **not** help: there the stack already
separates the siblings better than the tagged LM, and the two err on the same texts. The GPT siblings are where the
readers leave the most room.

## 🛡️ Safety of the new stage

- Runs last, after the submission is written; on any problem it keeps the stack's answers byte-identical
  (temporary file + `os.replace`).
- Skips itself when fewer than 20 minutes are left, if the adapter or head hash differs, if a drift check on 8 reference
  rows fails (feature shift and probability shift vs the local reading), or if it would change more than 25 % of the rows.
- Reads in fp16 on both T4s in parallel: about 0.2–0.35 s per text, a few minutes for the ~900 GPT-answered test texts.
- The quick save runs a smoke test and a rehearsal of the whole stage on 24 train rows (must end "applied" on both cards).

## ⏱️ Running it

- 🖥️ GPU T4 × 2, internet off. The saved version takes the short path (placeholder output); the scoring rerun executes
  everything (up to ~9 h), with every GLM pass inside a deadline and the class-LM stage inside its 20-minute guard.
- 📦 Attach [ntl-classlm-gpt4](https://www.kaggle.com/datasets/sanpier/ntl-classlm-gpt4) (adapter + head + reference rows) and the
  `qwen-lm/qwen-3/Transformers/4b-base` model; every other input is the base notebook's.

## 🙌 Credits

**mathleteutd** (this GLM queue ramp), **dennis6886** (queue calibration, guarded Fable return), **lightningv08**
(the pipeline, GSQ reader and artifacts), **lumibee** (PB-115 head and features), **estopadilla** (GLM likelihood stage
and runner), **ranjeet258** (Sibling Odds), **ozertuu** (the Apex line and ATLAS), **CHEN Han** (native expert),
**jamesliebel** and **tbn12321** (GLM-5.3 weight mirrors), the **Qwen team** (Qwen3-4B-Base), and the 39 dataset authors
whose generations trained the class-tagged LM (listed at the end). Full credits for the base notebook follow below. 💙

---


### Markdown cell 1

## 📜 The base notebook (mathleteutd's description, unchanged)

### Name That LLM | GLM Queue Ramp from Alpha 0.50

**What this is:** [dennis6886's GLM queue calibration](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return) (the 0.727 line with the 3-way log-odds share ramped from 0.35 to 0.45 at the end of the likelihood queue), run as published except:

| | base | this notebook |
|---|---|---|
| 3-way GLM log-odds share, first 30 % of the queue | 0.35 | **0.50** |
| the same at the end of the queue (30-40 %) | ramps to 0.45 | **ramps to 0.60** |

**Why:** the share of the 3-way GLM-5.3 / Flash / other log-odds has gained at every step on the public board (0.50 scored 0.728 on [lightningv08's 0.727](https://www.kaggle.com/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds)). Here dennis6886's ramp starts from that 0.50 instead of 0.35 and keeps its own +0.10 at the tail.

**How it works, in one line:** an ensemble of readers ranks the 18 models for every passage, two GLM models score the words of the passages that look like GLM's, and a last stage settles close calls between sibling models.

**Score noise:** the same code moves by about 0.001-0.003 from run to run.

**Credits:** lightningv08 (this pipeline, the Qwen3.8-27B GSQ reader and its artifacts), lumibee (the PB-115 likelihood head and its [public features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)), [ranjeet258](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) (Sibling Odds), dennis6886 (guarded fable return, the queue calibration), [estopadilla](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) (GLM likelihood stage, user prefix), and every author in the list at the end. GPU T4 x2, internet off; a saved version takes the short path, the scoring run executes everything.

### Markdown cell 38

## Credits and sources

**mathleteutd** combined LumiBee’s 40% coverage PB115 pipeline with RanJeet Gupta’s Sibling Odds decision. I use the exact version that scored 0.725. [Scored V12](https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199)

**goodpjw** measured the GLM timings used by the coverage calculation in that version.

**Lumibee** published the paired 115-feature training data, the logistic regression and LightGBM probability blend, and the three-way GLM calibration used here. [Scored hybrid V1](https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187) · [Token features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

**Zayd (zayd88903)** published the scored Sibling Odds reference. [Version 1](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm?scriptVersionId=373020342). **RanJeet Gupta** introduced its sibling-odds decision rule. The trained GSQ3 head and adapter are available in [my inference artifacts](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/versions/23).

**RanJeet Gupta** introduced the within-family correction used in the final decisions. [Sibling Odds V1](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350). His notebook credits **Areeb Ali**’s [guarded-Fable implementation](https://www.kaggle.com/code/areebbb/0-719-preserve-glm-to-fable-corrections).

**dennis6886** introduced the guarded Fable return in the Sibling Odds reference. [Scored V1](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=372174726) · [Earlier gate](https://www.kaggle.com/code/dennis6886/glm-256-and-a-fable-return-gate)

**prvsiyan** proposed the prompt-shaped user turn. **José Padilla (estopadilla)** evaluated the prefix variants and published the fitted likelihood classifiers. [José’s baseline](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) · [GLM head training](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)


### Ensemble lineage and inference


- **Alex Chilton** assembled the public attachments and reproduced the [scored 0.701 Apex release](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed?scriptVersionId=370092394). His [Llama 3.1 checkpoint attachment](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) provides the original Meta base used by the Llama reader.
- **LumiBee** supplied the [Apex v44 sibling residual and typographic rules](https://www.kaggle.com/code/lumibee/ntl-kiro-v44-apex-grandmaster). The residual adjusts relative scores among models in the same family while preserving their total probability.
- **Ertuğrul Özer (`ozertuu`)** developed the Apex ensemble line. **`lbjyang`** made the [0.684 public mirror](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror). **`feiyu26`** combined that stack with the likelihood stage in the [0.696 graft](https://www.kaggle.com/code/feiyu26/ntl-0684-v1-graft?scriptVersionId=369151207), and **Areeb Ali** reproduced that graft with [input and mount-order checks](https://www.kaggle.com/code/areebbb/0-696-this-actually-works?scriptVersionId=369569661).
- **José Padilla (`estopadilla`)** built [the GLM likelihood stage and its runner](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) and [trained the likelihood classifier](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train). **`jamesliebel`** published the [GLM-5.3 segment A](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror), [segment B](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror) and [Flash segments](https://www.kaggle.com/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror). The base model is from [Z.ai](https://huggingface.co/zai-org) and the runner uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).

### Trained readers and data

- **CHEN Han (`concyclics`)** developed the [multi-depth Qwen3-Embedding-8B expert](https://www.kaggle.com/code/concyclics/0-679?scriptVersionId=365653660) and supplied its five trained fold states.
- **Dhruv Tibarewal** supplied the [Qwen and Llama L24 adapters](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5), [matched-text pool](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean), and [offline wheels](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-offline-wheels).
- **Nuri Dudak** supplied the [Qwen3-14B v4 adapters](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4). **Nishant Dahal** released [two-stage LoRA weights](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora). **`vnton37nguyn`** trained the [Qwen2.5 in-style adapter](https://www.kaggle.com/code/vnton37nguyn/ntl-train-lora-qwen25-instyle).
- **Lucas Boesen** supplied the [encoder extraction notebook and encoder outputs](https://www.kaggle.com/code/lucasboesen/name-that-llm-extract-encoders2). **`crtproduction`** published the [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) and the flags identifying passages regenerated from or close to training prompts.
- [Qwen base models and tokenizers](https://www.kaggle.com/organizations/qwen-lm) are from the Qwen team. Adapter, corpus, checkpoint and library licenses remain with their respective releases. [Competition data and citation](https://www.kaggle.com/competitions/name-that-llm/data).


### Class-tagged GPT sibling LM (this version)

- Adapter, head and reference rows: [sanpier/ntl-classlm-gpt4](https://www.kaggle.com/datasets/sanpier/ntl-classlm-gpt4), on the
  [Qwen3-4B-Base](https://www.kaggle.com/models/qwen-lm/qwen-3) model by the Qwen team.
- Trained on public community generations (GPT-5.5 / 5.6-luna / 5.6-sol / 5.6-terra panels) from these datasets; thank you
  to their authors: [trnhip/ntl-api-gen](https://www.kaggle.com/datasets/trnhip/ntl-api-gen), [drjcfmd/ntl-generated-v2](https://www.kaggle.com/datasets/drjcfmd/ntl-generated-v2), [willrice/name-that-llm-openrouter-harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest), [arxitekton/ntl-claude-gen-v1](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1), [abdullah1afify/ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations), [abhinavsaipodugu/ntl-proxy-gpt-gemini-passages](https://www.kaggle.com/datasets/abhinavsaipodugu/ntl-proxy-gpt-gemini-passages), [vbandaru/ntl-extra-passages-w05](https://www.kaggle.com/datasets/vbandaru/ntl-extra-passages-w05), [aswathvanan/ntl-proxy-passages](https://www.kaggle.com/datasets/aswathvanan/ntl-proxy-passages), [alessandrolair/ntl-kaggle-benchmarks-generated-passages](https://www.kaggle.com/datasets/alessandrolair/ntl-kaggle-benchmarks-generated-passages), [kilupy/ntl-18-model-corpus](https://www.kaggle.com/datasets/kilupy/ntl-18-model-corpus), [zbigniewkirchner/ntl-extra-gpt-passages](https://www.kaggle.com/datasets/zbigniewkirchner/ntl-extra-gpt-passages), [darragh1walsh/ntl-kaggle-ai-gen-run-1](https://www.kaggle.com/datasets/darragh1walsh/ntl-kaggle-ai-gen-run-1), [alperen5252525/ntl-vertex-gemini-proxy-gpt-generations](https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations), [vidhikishorwaghela/ntl-own-proxy-generations](https://www.kaggle.com/datasets/vidhikishorwaghela/ntl-own-proxy-generations), [mathleteutd/ntl-12-model-proxy-passages](https://www.kaggle.com/datasets/mathleteutd/ntl-12-model-proxy-passages), [kaplinskiy/ntl-gpt-proxy-passages](https://www.kaggle.com/datasets/kaplinskiy/ntl-gpt-proxy-passages), [jadkutbi/ntl-own-proxy-generations](https://www.kaggle.com/datasets/jadkutbi/ntl-own-proxy-generations), [ziyuzhou1207/ntl-zz-proxy-generations](https://www.kaggle.com/datasets/ziyuzhou1207/ntl-zz-proxy-generations), [keshavatearth/ntl-gpt-new-prompts-v1](https://www.kaggle.com/datasets/keshavatearth/ntl-gpt-new-prompts-v1), [zitaoxu2002/ntl-proxy-passages-pre-ruling](https://www.kaggle.com/datasets/zitaoxu2002/ntl-proxy-passages-pre-ruling), [dophuchung/ntl-proxy-generations](https://www.kaggle.com/datasets/dophuchung/ntl-proxy-generations), [philipvallen/ntl-pools](https://www.kaggle.com/datasets/philipvallen/ntl-pools), [haileycheng/name-that-llm-same-prompt-passages](https://www.kaggle.com/datasets/haileycheng/name-that-llm-same-prompt-passages), [michaelsemenoff/ntl-pool-v3](https://www.kaggle.com/datasets/michaelsemenoff/ntl-pool-v3), [alperen5252525/ntl-public-passage-pool-v1](https://www.kaggle.com/datasets/alperen5252525/ntl-public-passage-pool-v1), [prvsiyan/ntl-own-prompt-generations-v1](https://www.kaggle.com/datasets/prvsiyan/ntl-own-prompt-generations-v1), [trnhip/ntl-proxy-gen](https://www.kaggle.com/datasets/trnhip/ntl-proxy-gen), [earthmaker/ntl-own-prompt-generations](https://www.kaggle.com/datasets/earthmaker/ntl-own-prompt-generations), [asiralabi/ntl-src](https://www.kaggle.com/datasets/asiralabi/ntl-src), [rainycloudss/ntl-free-proxy-fresh-prompts](https://www.kaggle.com/datasets/rainycloudss/ntl-free-proxy-fresh-prompts), [simonrba/ntl-pool-extra](https://www.kaggle.com/datasets/simonrba/ntl-pool-extra), [pardheev/ntl-proxy-extra-passages](https://www.kaggle.com/datasets/pardheev/ntl-proxy-extra-passages), [arxitekton/ntl-claude-gen-v2](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v2), [dedruck/ntl-proxy-gen](https://www.kaggle.com/datasets/dedruck/ntl-proxy-gen), [illiadolenko/ntl-generated-corpus-v1](https://www.kaggle.com/datasets/illiadolenko/ntl-generated-corpus-v1), [lucasboesen/ntl-free-proxy-generations](https://www.kaggle.com/datasets/lucasboesen/ntl-free-proxy-generations), [zeminglii/ntl-own-exact-route-generations](https://www.kaggle.com/datasets/zeminglii/ntl-own-exact-route-generations), [michaelsemenoff/ntl-own-extra-v1](https://www.kaggle.com/datasets/michaelsemenoff/ntl-own-extra-v1), [swaroopmeher/ntl-public-data-sub1020](https://www.kaggle.com/datasets/swaroopmeher/ntl-public-data-sub1020).



## name-that-llm-reference-lm-redivide.ipynb

Notebook SHA-256: `8306d3bd0fce52acab4abe3977ce8057268836cfce44fe701c8c014bee30e049`

### Markdown cell 0

# PB-115 + Llama reference-likelihood reader

This keeps the scored 0.725 pipeline. On the same 40% GLM-mass rows it scores the passage once with Llama-3.1-8B base and builds the public 24 reference-likelihood features. A second 18-class logistic head sees GLM + reference features and may re-divide only the 16 non-GLM probabilities; GLM probabilities remain unchanged. The published PB-115 bench showed +0.001 to +0.003 on covered rows, with Llama best at +0.003 and 8-11 positive splits out of 12. Any reference failure falls back to the unchanged 0.725 PB-115 head.

### Markdown cell 1

# Name That LLM | PB115 Coverage + Sibling Odds

**What this is:** [lumibee's 0.724](https://www.kaggle.com/code/lumibee/0-724-pb-115-likelihood-unlocked-glm-coverage) (PB-115 likelihood head, GLMs read up to 40 % of the texts), run as published except:

| | base | this notebook |
|---|---|---|
| close calls inside Claude, GPT or Gemini | sibling residual only | **+ [ranjeet258's](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) Sibling Odds** (weight 0.55, margin under 0.8) |

**Why:** the likelihood stage also says which sibling a text leans to, and Sibling Odds uses that when the top two are close. It was published on runs that read at most 30 % of the texts; here 40 % are read. On the 30 % version [alexchilton](https://www.kaggle.com/code/alexchilton/name-that-llm-0-722-what-moved-the-board) measured it at 0.721 against 0.722 without it, so treat this as an experiment.

**How it works, in one line:** an ensemble of readers ranks the 18 models for every passage, then two GLM models say how likely they find the actual words of the texts that look like GLM's, and a last stage settles close calls between sibling models.

**Score noise:** the same code moves by about 0.001-0.003 from run to run.

**Credits:** lumibee (this pipeline, the PB-115 head and its [features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)), ranjeet258 (Sibling Odds), [dennis6886](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return) (guarded fable return), [estopadilla](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) (GLM likelihood stage, user prefix), [lightningv08](https://www.kaggle.com/code/lightningv08/0-724-glm-pb115-sibling-odds-qwen3-8-27b) (GSQ reader and artifacts) and every author in the list at the end. GPU T4 x2, internet off; a saved version takes the short path, the scoring run executes everything.

### Markdown cell 29

## Credits and Sources

This notebook builds on shared work across the *Name That LLM* community:

- **José Padilla (`estopadilla`)**: GLM-5.3 / GLM-5.3-Flash likelihood stage, `ntl-segrun`, and `ntl-glm-likelihood-train`.
- **Alex Chilton (`alexchilton`)**: Public reproducible stack reference and LB variance analysis.
- **`lightningv08`**: GLM-likelihood / Qwen3.8-27B GSQ3 / native-expert integrations.
- **Areeb Ali (`areebbb`) & `dennis6886`**: Guarded Fable return gate and public Apex workflow.
- **`goodpjw`**: Calibrated GLM timing constants (`638.4s / 1325.7s`).
- **`ranjeet258` & `zayd88903`**: Sibling-odds reference experiments.
- **`dhruvtibarewal`, `ozertuu`, `lbjyang`, `feiyu26`, `jamesliebel`**: Stage-1 reader ensemble (`infer.py`), residual refinement (`pngy_residual.py`), adapters, and quantized GLM GGUF mirrors.
- **`lumibee` (`UJS`)**: PB-115 paired token-aligned dataset (`lumibee/ntl-prefixb-full-115`), balanced 18-class marginal calibration, `all_glm_out` guard, unlocked `--max-cover 0.40` / `--hybrid-alpha 0.35` tuning, and joint typographic invariant masking.



## ntl-0731-tiebreak.ipynb

Notebook SHA-256: `a122ea44f9eee0795680adcf48afef82e8b04e58fb65842386f7a25ee44cdbea`

### Markdown cell 0

**Ours (tie-break + house-first, added to this notebook; the stack below is unchanged):** at the start our models run in the background — cl7 OLMo-2-7B (LoRA24 recipe, 5 folds, GPU 0) and cl5 Llama-3B / OLMo-1B / SmolLM2-1.7B / Qwen3-4B (5 folds each, GPU 1); the stack waits for them at most `CL6_LIMIT_MIN` = 40 min before its Stage 1. After the last step: (a) **house-first** (`HOUSE_ZERO = 'stack'`): on rows not protected by the GLM steps whose answer is the stack's own argmax, the two lighter houses (gemini | claude+glm | gpt+kimi+qwen) are zeroed and the answer is the best non-GLM class of the heaviest house; (b) **sibling tie-break**: only where the stack's top-2 are siblings (claude/gpt/gemini) with a log-prob gap < 0.2 and our model (0.3 OLMo + 0.7 cl5) gives the 2nd class ≥ 0.7. GLM / V1 rows and rows changed by later rules (pair assignment, sibling odds) are never touched. The saved version checks every fold of our models against its training run.
Attach also: the datasets of `name-that-llm-cl7-olmo2-7b-stage2-gpu` (OLMo), `name-that-llm-cl5-selected-tpu` (cl5 weights), `name-that-llm-cl5-bases-cpu` (cl5 cut bases).

### Markdown cell 1

# 0.731+ | Clean 0.730 Consensus (`Sinkhorn 0.35`) + Bagged PB-115 (`Exp 89` Conf) + `Exp 79` Word/Char4 Pair Assignment (`v115`)

Clean, **100% transparent**, offline Dual-T4 pipeline built on the exact **`0.730`** Stage-1 consensus (`GSQ-27B` first + `Native Q8` second + `Sinkhorn 0.35/0.35`) with four zero-GPU-overhead upgrades verified on 5-fold `GroupKFold(prompt_id)` + `300x k=2` + `60x Dirichlet` against our `0.730` reference:

| Stage | Configuration in `v115` | Verified Evidence |
| :--- | :--- | :--- |
| **Stage 1 Backbone** | Exact `0.730` (`v41`/`kozykappa`): 5x L24 (`twin=0.35`) + `DeBERTa` -> **`GSQ-27B (0.0325, 5400s, 4.5h)` FIRST** -> **`Native Q8 (0.40, 7.15h guard)` SECOND** + Sinkhorn **`0.35 / 0.35`**; exports plain L24 reader blend (`/kaggle/temp/assignment-readers.npz`) | Preserves full Native Q8 (`0.40`) + `0.35` Sinkhorn parity (`0` extra GPU time) |
| **Stage 2 Likelihood** | **Bagged PB-115 (`55% [0.25·LR(0.015) + 0.50·LR(0.025) + 0.25·LR(0.050)] + 45% 5-seed LGB`)**, `glm_mass` queue, `--hybrid-alpha 0.50 -> 0.62`, `--marg-w 1.2`, **`confidence_multipliers(ll)` (`0.85..1.15`, `Exp 89`)** | Calibrated variance reduction across head regularization & sample confidence |
| **Stage 3 Decisions** | `Residual` + `fable_return` + narrower Sibling Odds (`clip +-2.5`, **`gap < 0.60`**) + canonical 3 typo masks + **Typography-Safe `PromptConflicts` (`Word (1,2) >= 0.20` + `Char 4-gram >= 0.40`, `w=0.5`, `Exp 79`)** | **`+0.01222` 5F OOF**, **`283W / 17L`** (`300x k=2`), **`60W / 0L`** (`60x` Dirichlet) vs `0.730` ref |


### Markdown cell 2

## 1. Deterministic Asset Resolution & Environment Setup
Explicit mount-alias resolution across all 44 attached Kaggle datasets, kernels, and models (`pinned_assets.py`), offline wheel installation, and clean training/open-pool alignment.

### Markdown cell 9

## 2. Core Inference & Calibration Modules
Modular Python components exported to the working directory: stylometric sibling refinement (`pngy_residual.py`), dual-GPU queue (`pipe.py`), shared-prompt Bayesian Gaussian head (`gauss.py`), ATLAS (`atlas_infer.py`), Native Q8 (`native_q8.py`), spectral prefit reader (`ntl660_readout.py`), GSQ-27B (`gsq_*.py`), prompt-group propagation (`qwen_groups.py`), and the Stage-1 ensemble orchestrator (`infer.py`).

### Markdown cell 24

## 3. Stage-1 Multi-Backbone Ensemble Execution
Configures the five L24 LoRA backbones, DeBERTa encoder, Bayesian Gaussian weights, Sinkhorn-Knopp prior mix, Native Q8 share, and GSQ-27B share; runs a fast prefit smoke test on commit (`FAST_COMMIT=True`) and full dual-T4 inference during competition reruns.

### Markdown cell 25

### Complementary Multi-Architecture Stack (`comp_stack.py`)

Generates ensemble logits (`/kaggle/working/comp_logit.npy`) across 16 complementary experts (Stylegram TF-IDF, UltraBERT-380M, DeBERTa-v3-Large, ELECTRA-Large, Desklib, LoRA-24 variants, Token-Attention, Bayesian Gaussian heads, and conditional family gates) fused at `--comp_w 0.15`.

### Markdown cell 31

## 4. Stage-2 User-Conditioned GLM-5.3 & Flash Likelihood Engine (`ll_prefixB / L160`, `W = 1.5`)
Transparently stages `segio.py`, `features.py`, `run_pipeline.py`, `v1_stage.py`, and the refitted `ll_model.json` head directly into `/kaggle/temp/v1`, resolves the `llama.cpp b12247` (`ntl-glm-prefix-ab`) binary with CUDA 13 libraries and all 25 pinned IQ3_XXS GGUF segments, runs a real GPU smoke test on commit, and executes priority-ordered shrink-safe likelihood scoring during competition reruns.

### Markdown cell 41

## 5. Stage-3 All-GLM-Out Guard, Sibling Odds, Mass-Preserving Residual & Typographic Invariants

Combines the **PB-115 Hybrid Apex** and **Sibling Odds** SOTA pipeline:
1. **All-GLM-Out Protection Guard (`fable_return`)**: Protects all PB-115 causal likelihood transitions away from GLM (`glm-5.3`, `glm-5.3-flash`) against downstream override.
2. **Within-Family Sibling Odds (`+0.55`)**: Uses `_post - base_lp` within-family log-odds shifts for close (`top[:, -1] - top[:, -2] < 0.8`) Claude, GPT, and Gemini decisions.
3. **Mass-Preserving Sibling Residual (`pngy_residual.py`)** & **Typographic Invariants** (`' — '`, `'’'`, `'—'`).

### Markdown cell 44

## 6. Credits, Acknowledgements & Licensing

This notebook integrates verified community breakthroughs into a clean, 100% transparent, open-access architecture without obfuscation or encrypted blobs. All code is independently verifiable and reproducible. Full credit belongs to the competitors whose ideas, models, and findings power each component:

### 0.720+ SOTA Breakthroughs & Sibling Disambiguation
- **Ranjeet (`ranjeet258`)**: Created [Name That LLM | Sibling Odds](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds), pioneering relative likelihood odds adjustment for close intra-family sibling pairs to establish the **0.720 Public SOTA**.
- **Jiaobin Liu (`jiaobinliu`)**: Analyzed direct candidate margin constraints in sibling odds ([Sibling Odds Candidate Margin](https://www.kaggle.com/code/jiaobinliu/name-that-llm-sibling-odds-candidate-margin)).
- **Mathlete (`mathleteutd`)**: Extended Guarded Returns to all models ([Sibling Odds + Guarded GLM Returns](https://www.kaggle.com/code/mathleteutd/name-that-llm-sibling-odds-guarded-glm-returns)), ensuring high-confidence flips from GLM to any model are preserved, and pioneered post-likelihood fallback probabilities in typography.
- **Dennis (`dennis6886`)**: Formulated the Guarded Fable Return Gate ([GLM User Prefix - Guarded Fable Return](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return)), protecting critical causal likelihood flips from GLM to `claude-fable-5`.
- **`goodpjw2008`**: Calibrated the dual-T4 GLM runtime cost clock ([User Prefix + Calibrated GLM Clock](https://www.kaggle.com/code/goodpjw2008/name-that-llm-user-prefix-calibrated-glm-clock)).
- **Ross Wade (`rosswade`)**: Authored [The GLM stage was being undone](https://www.kaggle.com/code/rosswade/name-that-llm-the-glm-stage-was-being-undone).
- **Mirza Ishran (`mzishran`)**: Formulated `reconcile_typography()` ([When GLM and Fable Disagree](https://www.kaggle.com/code/mzishran/name-that-llm-when-glm-and-fable-disagree)) resolving contradictory em-dash and curly apostrophe collisions.

### 0.716 User-Prefix GLM Breakthrough & Apex Lineage
- **José Padilla (`estopadilla`)**: Authored [0.716 | Robust GLM-5.3 Likelihood + User Prefix](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix?scriptVersionId=370363383), built `ntl-segrun` (`llama.cpp b12247` + CUDA 13 in [ntl-glm-prefix-ab](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)), designed the shrink-on-overrun segment executor, and refitted `ll_model.json` (`ll_prefixB/L160`, `W=1.5`, `+0.014` OOF).
- **`prvsiyan`**: Contributed the insight to condition GLM likelihood evaluation on a length-matched synthetic `<|user|>` turn prompt (and shared the extended dataset).
- **`jinghengwu`**: Hosted the active public GLM-5.3 and GLM-5.3-Flash `IQ3_XXS` GGUF layer-segment datasets ([A](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a), [B](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b), [Flash](https://www.kaggle.com/datasets/jinghengwu/ntl-flash-iq3xxs-segs)).
- **Vladislav Lavrentev (`lightningv08`) & `k3rn3l`**: Pioneered unsupervised mutual-neighbor within-family collision exclusion (`blind_neighbors` + `collision`) across `gpt-`, `claude-`, and `gemini-` sibling pairs.
- **LumiBee (`lumibee`)**: Developed the Apex v44 mass-preserving sibling residual (`pngy_residual.py`) and typographic invariant rules.
- **Alex Chilton (`alexchilton`)**: Assembled the reproducible all-public stack reference and hosted Meta Llama 3.1 8B.
- **Vladislav Lavrentev (`lightningv08`)**: Engineered deterministic `pinned_assets.py`, complementary stack isolation, native Q8 porting, and GSQ-27B calibration.
- **Areeb Ali (`areebbb`)**, **`feiyu26`**, **Ömer Faruk Merey (`omerfarukmerey`)**, **`sanpier`**, **`lbjyang`**, and **`ozertuu`**: Built and open-sourced the 0.684 LoRA + Native Q8 + GSQ-27B stack, 0.696 V1 graft, 0.706–0.709 extended token windows, and 0.716–0.718 verified pipelines.

### Pretrained Readers, Adapters & Corpora
- **CHEN Han (`concyclics`)**: Multi-depth 5-fold Qwen3-Embedding-8B expert.
- **Dhruv Tibarewal (`dhruvtibarewal`)**, **Nuri Dudak (`nuridudak`)**, **Nishant Dahal (`nishantdahal`)**, **`vnton37nguyn`**, **Joseph Adamski (`josephadamski91`)**, **Kirill Tym (`kirilltym`)**, **Zbigniew Kirchner (`zbigniewkirchner`)**, **Lucas Boesen (`lucasboesen`)**, **`pjmathematician`**, **`crtproduction`**, **`seyitkaangunes`**, **`abdullah1afify`**, **`dophuchung`**, and **`bbucxi`**.
- **Base Foundation Weights:** Z.ai (GLM-5.3), Qwen Team (Qwen2.5, Qwen3, Qwen3-Embedding), Meta Platforms (Llama 3.1 Community License), `llama.cpp / ggml` (MIT).

- **`c0nn1e` & `flexonafft` (Igor Zharov)**: Published the matched `gemini-3.7-flash` / `gemini-3.8-flash` pairs dataset (`c0nn1e/ntl-gemini-37-38-flash-matched-pairs`) and within-prompt pairwise `CharacterRanker` refinement (Experiment 68).



## name-that-llm-glm-review-and-sibling-odds.ipynb

Notebook SHA-256: `7f1f2bfc2cf80ff45b1b7e219cbfb86afc378be93315d6bea5e68e48a0f31d6e`

### Markdown cell 0

# [Online-1209-5] Lightning v22 Sinkhorn target prior 0.50

On the ±2.50 branch, move only the Sinkhorn target's prior share from 0.35 to 0.50. Keep Sinkhorn correction strength 0.30. Another public notebook tests 0.65 with 0.30 strength, and its exact-version public score is unconfirmed. [Comparison source](https://www.kaggle.com/code/flexonafft/ntl-when-the-ensemble-disagrees?scriptVersionId=380296923).

### Markdown cell 1

# Name That LLM - GLM Review and Sibling Odds

This release adapts [Lightning v22](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote?scriptVersionId=375920774), which was first in the public Code listing at 0.730. The change tightens the within-family likelihood odds cap from ±3.0 to ±2.5 for Claude, GPT, and Gemini. The GLM review queue is reused.

The [earlier run of this change](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=378375273) scored **0.730 Public BA**. Kaggle scores this notebook's submission separately. GLM mirrors, the original Open Pool row projection, and upstream credits are documented below.

### Markdown cell 2

# [Original-0.730] Lightning v22 exact inference reproduction | 1205

Lightning v22 inference, using file-verified identical GLM mirror shards and the exact original ordered Open Pool v19 projection. The attached storage paths and the preview checks are the compatibility changes. Kaggle's public Code listing shows the upstream result as 0.730.

[Lightning v22 by lightningv08](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote?scriptVersionId=375920774).

### Markdown cell 3

# Independent GLM sibling vote

The [0.730 V8 from mathleteutd](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086) combines the reader ensemble with token likelihoods from GLM-5.3 and GLM-5.3-Flash. LumiBee's PB115 head corrects the reader probabilities on selected passages. Dennis6886's queue ramp increases the weight given to GLM family evidence late in the queue, and RanJeet Gupta's Sibling Odds refines close within-family decisions.

I’m **Vladislav Lavrentev (lightningv08)**. I keep my trained Qwen3.8-27B GSQ3 reader at 3.25% and the original 40% coverage cap. When PB115 changes the preferred GLM sibling, I ask the older 54-feature likelihood classifier to arbitrate. If it still favors the reader's original sibling, I average the two conditional log-odds while preserving the corrected probability of the GLM family. Both classifiers use token scores from the same two GPU passes.

| Earlier version | Change | Public score |
|---|---|---:|
| [mathleteutd V8](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086) | Qwen 3.25%, PB115 ramp 0.50–0.60 | 0.730 |
| [My V15](https://www.kaggle.com/code/lightningv08/0-728-qwen3-8-27b-pb115-queue-ramp?scriptVersionId=375042459) | Qwen 3.5%, same PB115 ramp | 0.728 |
| [My V18](https://www.kaggle.com/code/lightningv08/0-728-qwen3-8-27b-pb115-queue-ramp?scriptVersionId=375042967) | Qwen 3.25%, partial restoration of non-GLM odds in the queue tail | 0.728 |
| [My V19](https://www.kaggle.com/code/lightningv08/0-728-qwen3-8-27b-pb115-queue-ramp?scriptVersionId=375043373) | Qwen 4%, same PB115 ramp | 0.723 |

The figures below illustrate the V8 reference pipeline. The experiment changes the decision described above. All variants use the same GPU readers.


### Markdown cell 38

## Credits and sources

[Kaushik Srinivasan’s analysis](https://www.kaggle.com/code/kaushikkaushik/ntl-honest-oof-and-prompt-grouped-cv) separated the gains of likelihood evidence from changes to reader weights. I use the existing 54-feature classifier as a second opinion on the two GLM siblings.

**dennis6886** introduced the queue-position ramp in the [GLM User Prefix notebook](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return). **mathleteutd** tested the 0.50 starting contribution and released the [scored V8](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086) that supplies the inference code and attached assets here. In [the preceding PB115/Sibling Odds pipeline](https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199), mathleteutd combined LumiBee’s coverage change with RanJeet Gupta’s decision rule.

**goodpjw** measured the GLM timings used by the coverage calculation in that version.

**Lumibee** published the paired 115-feature training data, the logistic regression and LightGBM probability blend, and the three-way GLM calibration used here. [Scored hybrid V1](https://www.kaggle.com/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187) · [Token features](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)

**Zayd (zayd88903)** published the scored Sibling Odds reference. [Version 1](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm?scriptVersionId=373020342). **RanJeet Gupta** introduced its sibling-odds decision rule. The trained GSQ3 head and adapter are available in [my inference artifacts](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/versions/23).

**RanJeet Gupta** introduced the within-family correction used in the final decisions. [Sibling Odds V1](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350). His notebook credits **Areeb Ali**’s [guarded-Fable implementation](https://www.kaggle.com/code/areebbb/0-719-preserve-glm-to-fable-corrections).

**dennis6886** introduced the guarded Fable return in the Sibling Odds reference. [Scored V1](https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return?scriptVersionId=372174726) · [Earlier gate](https://www.kaggle.com/code/dennis6886/glm-256-and-a-fable-return-gate)

**prvsiyan** proposed the prompt-shaped user turn. **José Padilla (estopadilla)** evaluated the prefix variants and published the fitted likelihood classifiers. [José’s baseline](https://www.kaggle.com/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix) · [GLM head training](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab)


### Ensemble lineage and inference


- **Alex Chilton** assembled the public attachments and reproduced the [scored 0.701 Apex release](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed?scriptVersionId=370092394). His [Llama 3.1 checkpoint attachment](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) provides the original Meta base used by the Llama reader.
- **LumiBee** supplied the [Apex v44 sibling residual and typographic rules](https://www.kaggle.com/code/lumibee/ntl-kiro-v44-apex-grandmaster). The residual adjusts relative scores among models in the same family while preserving their total probability.
- **Ertuğrul Özer (`ozertuu`)** developed the Apex ensemble line. **`lbjyang`** made the [0.684 public mirror](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror). **`feiyu26`** combined that stack with the likelihood stage in the [0.696 graft](https://www.kaggle.com/code/feiyu26/ntl-0684-v1-graft?scriptVersionId=369151207), and **Areeb Ali** reproduced that graft with [input and mount-order checks](https://www.kaggle.com/code/areebbb/0-696-this-actually-works?scriptVersionId=369569661).
- **José Padilla (`estopadilla`)** built [the GLM likelihood stage and its runner](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4) and [trained the likelihood classifier](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train). **`jamesliebel`** published the [GLM-5.3 segment A](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-a-mirror), [segment B](https://www.kaggle.com/datasets/jamesliebel/glm53-iq3xxs-segs-b-mirror) and [Flash segments](https://www.kaggle.com/datasets/jamesliebel/glm53-flash-iq3xxs-segs-mirror). The base model is from [Z.ai](https://huggingface.co/zai-org) and the runner uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).

### Trained readers and data

- **CHEN Han (`concyclics`)** developed the [multi-depth Qwen3-Embedding-8B expert](https://www.kaggle.com/code/concyclics/0-679?scriptVersionId=365653660) and supplied its five trained fold states.
- **Dhruv Tibarewal** supplied the [Qwen and Llama L24 adapters](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5), [matched-text pool](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-matched-clean), and [offline wheels](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-offline-wheels).
- **Nuri Dudak** supplied the [Qwen3-14B v4 adapters](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4). **Nishant Dahal** released [two-stage LoRA weights](https://www.kaggle.com/datasets/nishantdahal/ntl-two-stage-lora). **`vnton37nguyn`** trained the [Qwen2.5 in-style adapter](https://www.kaggle.com/code/vnton37nguyn/ntl-train-lora-qwen25-instyle).
- **Lucas Boesen** supplied the [encoder extraction notebook and encoder outputs](https://www.kaggle.com/code/lucasboesen/name-that-llm-extract-encoders2). **`crtproduction`** published the [Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) and the flags identifying passages regenerated from or close to training prompts.
- [Qwen base models and tokenizers](https://www.kaggle.com/organizations/qwen-lm) are from the Qwen team. Adapter, corpus, checkpoint and library licenses remain with their respective releases. [Competition data and citation](https://www.kaggle.com/competitions/name-that-llm/data).



## ntl-the-line-up-who-is-mistaken-for-whom.ipynb

Notebook SHA-256: `178ae22de67e79eefd7c72f195244a92c7b2ada34457e254d861245fc26e7634`

### Markdown cell 0

# 🔎 NTL · The Line-up: Who Is Mistaken for Whom? | 0.734

Eighteen models, one passage each time: which one wrote it? Before the heavy pipeline, a plain question about the suspects themselves.

| | |
|---|---|
| **Q1** | How far does a plain character n-gram model get, out of fold? |
| **Q2** | Which models does it mistake for which? |
| **Q3** | What does that say about where a 0.734 pipeline spends its effort? |

The line-up cell runs only in the saved version (a few minutes on CPU) and is skipped in the scoring rerun. The submission comes from the public **0.734** pipeline (sanpier's class-tagged GPT sibling LM, as packaged by areebbb with a GPT apostrophe veto), run below with its code cells unchanged.


### Markdown cell 1

## The line-up

- **Data:** the 2,699 training passages, 150 per model (one has 149).
- **Model:** character n-grams (2–5, word-boundary aware, TF-IDF) → multinomial logistic regression.
- **Out of fold:** 5 folds **grouped by prompt**, so a prompt is never in both the fitting and the scoring part. Every model answered the same prompts, so without grouping the model would learn the topic, not the writer.
- **Read-out:** the confusion matrix as a share of each true model (rows sum to 100%), and the pairs confused most often in either direction.


### Markdown cell 3

## Answers

**Q1 · 0.307 balanced accuracy**, against 0.056 for guessing: plain character statistics already separate the writers a lot, but far from 0.734.

**Q2 · The mistakes stay inside families.** The ten most confused pairs are nine sibling pairs and one surprise:
- the three Gemini Flash versions (3.6 / 3.7 / 3.8) are mistaken for each other 17–30% of the time, while Gemini 3.1 Pro is the most recognisable model in the set (67% correct);
- the four GPT-5.6/6 variants (luna, sol, terra, astra) form one block: four of the top ten pairs, 15–17% each;
- GLM-5.3 and its Flash version: 18%; and **GLM is taken for Claude**: GLM-5.3 is predicted as Claude Fable 5 and as Claude Opus 5 14% of the time each (GLM-5.3 Flash: 8–9%);
- the surprise: **GPT-5.5 and Kimi K3**, 17%, across families.

**Q3 · Where the effort goes.** Telling the families apart is the easy part. The 0.734 pipeline below spends its heavy machinery exactly on the blocks above: token likelihoods from GLM-5.3 and GLM-5.3-Flash with a queue ramp for the GLM pair, LumiBee's PB115 head and RanJeet Gupta's Sibling Odds for close within-family decisions, and, new in the 0.734, a **class-tagged language model that re-decides among the four GPT siblings** (GPT-5.5, GPT-5.6 luna / sol / terra), followed by a straight-apostrophe veto (`'` appears in 0 of 150 sol and 1 of 150 luna training passages). The GPT block in Q2 is the one the latest gain came from.

## Credits

- **Saner Turhaner (sanpier)**: [0.734 | GLM Ramp + Class-Tagged GPT Sibling LM](https://www.kaggle.com/code/sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm): the class-tagged GPT sibling LM and its assets; 36 of the 37 pipeline cells below.
- **Areeb Ali (areebbb)**: [0.734 | Every Model Leaves a Fingerprint](https://www.kaggle.com/code/areebbb/0-734-every-model-leaves-a-fingerprint), the version run here: the GPT apostrophe veto and the input and output checks.
- **lightningv08** and everyone the pipeline credits (LumiBee, RanJeet Gupta, dennis6886, José Padilla, Ertuğrul Özer); **crtproduction** for the Open Pool; **tbn12321** for the GLM-5.3 segment mirrors.


### Markdown cell 4

## The pipeline: areebbb's public 0.734, its 37 code cells unchanged below

The cells below are the code of [0.734 | Every Model Leaves a Fingerprint](https://www.kaggle.com/code/areebbb/0-734-every-model-leaves-a-fingerprint) by Areeb Ali, in its order, with the same inputs and the same Docker image. Its section notes explain every cell; read them there.

