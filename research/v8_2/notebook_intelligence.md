# V8.2 public notebook intelligence

## Scope and evidence

The eight notebooks in `public notebook/` were parsed as JSON. Their code cells were not run. Source written through notebook `%%writefile` cells was extracted for static review to `references/v8_2_public_notebooks/extracted/`; original notebook and extracted module SHA-256 values are recorded in `references/v8_2_public_notebooks/notebook_manifest.json` and `module_inventory.csv`. The scan covered 341 cells and extracted 151 module instances. These counts are instances, not unique implementations.

The request named `ntl-0730-queue-ramp(1).ipynb`; that exact file was not present in the supplied directory. The supplied `ntl-0730-queue-ramp.ipynb` was inspected. The distinct root-level `ntl-0730-queue-ramp.ipynb` remains an unmodified user file and was not substituted silently. The supplied queue-ramp notebook SHA-256 is `afaca8e43da70c0577d269caf8a20fe55cdd16a9d7974f41b22631d835c8535e`.

## Lineage, not eight independent systems

The queue-ramp, tiebreak, fork, reference-likelihood, sibling-odds, and lineup notebooks reuse many of the same modules. Exact source hashes in the module inventory show repeated implementations of `pipe.py`, `gauss.py`, `native_q8.py`, `atlas_infer.py`, `gsq_*`, `infer.py`, `comp_stack.py`, `qwen_groups.py`, and `adapter.py`. `clm_member.py` is shared by the class-tagged GPT notebook and the lineup notebook. Some stages and decision rules vary by fork. The `shared_lineage.md` document records this lineage.

The lineup notebook explicitly says its public 0.734 scoring run reuses the class-tagged GPT pipeline and its character n-gram line-up analysis is run only in the saved notebook version, not in the scoring rerun. Its saved OOF result (character n-gram BA 0.307) is author-reported notebook output, not the Kaggle score and not an independent reader submission.

## Active neural architecture found in executable source

The queue-ramp executable configuration declares five `l24` readers and one encoder reader: `q14v5` (weight 3.0), `q8v5` (2.0), `ll8v5` (1.0), `n14b_clean` (2.5), `q25_14` (1.0), plus `deb` (1.0). The L24 path selects layers `[2, 4, 6, 8, 12, 16, 20, 24]`; it truncates Qwen3-14B to 27 decoder layers, Qwen3-8B and Llama-3.1-8B to 24, and applies the active adapter list declared in the notebook runtime. The reader extracts each selected layer's final non-padding token vector, applies learned per-depth LayerNorms, and scores with plain and centered linear heads. Centered heads subtract the mean representation within inferred prompt groups. Some configs include a Gaussian head fitted on training representations. The class weights above are reference configuration, not V8.2-selected blend weights.

The optional native reader is a separate Qwen3-Embedding-8B architecture with 36 layers, rank-16 LoRA wrappers on seven projections per layer, eight selected depths `(3, 6, 9, 12, 18, 24, 30, 36)`, and separate plain/centered 18-way heads. It loads five fold trainable states from safetensors and can shard layers across two GPUs. The implementation has an explicit 512-token windowing policy and weights window predictions by token coverage. Its enabled status depends on the notebook flags and attached assets.

The GSQ reader source has a 64-layer text model, hidden size 5120, 3-bit group quantization, Triton/custom execution paths and subprocess-based stage management. This contradicts the display label “Qwen3.8-27B”; that label is not enough to establish the exact base model. It is excluded from execution until the actual checkpoint card, revision, quantization provenance and custom kernels are reviewed.

## Execution path and preview caveat

Several notebooks implement a `FAST_COMMIT` path. In the supplied class-tagged notebook it is selected for interactive sessions when `KAGGLE_IS_COMPETITION_RERUN` is absent and the visible test has fewer than 50 rows. That path writes a one-class placeholder before the later test-output cell; another notebook version uses a character n-gram preview classifier. Expensive model and likelihood stages are under `if not FAST_COMMIT`. These paths are not genuine reader diagnostics and were not copied or run. A successful interactive preview therefore does not establish that the full scoring path ran. Any diagnostic we prepare must use a separately named diagnostic mode and execute real inference.

## Public score claims

The supplied 0.730/0.734 notebooks describe public leaderboard results and explicitly note approximately 0.001–0.003 variation across reruns. The class-tagged notebook reports 0.733, while the sibling-odds/lineup notes describe component changes and lineage. These values are publisher/author-reported public scores. They are not LLMPrint reproductions. Notebook cell outputs, public claims, OOF arrays and Kaggle’s authenticated LLMPrint submission history are kept as separate evidence classes in the V8.2 registries.

## Static execution-risk findings

No extracted code has been imported or executed. Review markers include `torch.load`, `joblib.load`, `trust_remote_code=True`, subprocess invocation, optional wheel installation, Triton imports and custom kernel code. The class-tagged reader's adapter is safetensors and has explicit hash and reference-drift checks, but its notebook launcher, base model and external source provenance still require independent validation. Unsafe checkpoint loading in other public readers requires conversion or a documented trusted path before use.

## Immediate decision

The strongest next standalone research lead is the class-tagged GPT specialist because its stated dependency is Qwen3-4B-Base plus a compact adapter/head and it does not require GLM checkpoints. It is not yet authorized for inference: source-generated data lineage and applicable output-use terms need resolution, and its published internal OOF claim has not been replayed by LLMPrint. CL5/CL6 fold predictions and checkpoints are likewise not accepted for deployment. No notebook or model has been submitted under V8.2.
