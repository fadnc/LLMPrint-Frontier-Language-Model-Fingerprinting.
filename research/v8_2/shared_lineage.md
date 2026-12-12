# Shared lineage and contribution map

| Component | Present in supplied material | Attribution / evidence class | V8.2 status |
|---|---|---|---|
| L24 multi-depth LoRA readers | Queue-ramp and forks; same module families and adapters | Public architecture; exact execution config found in notebook code | Static review only |
| Gaussian representation head | `gauss.py` reused across queue-ramp variants | Public component; fitted from official training representations in notebook runtime | No reproduction |
| Native Qwen3-Embedding-8B reader | `native_q8.py`, five fold trainable states referenced | Public component; 36-layer, eight-depth, rank-16 adapter implementation | Asset/license/source audit incomplete |
| ATLAS Qwen reader | `atlas_infer.py` reused | Public component; optional path | Not active in the extracted default config reviewed; provenance separate |
| GSQ quantized reader | `gsq_infer*`, `gsq_stage.py` | Public component; custom Triton/process execution | Exact base identity unresolved; not run |
| PB115 GLM likelihood | Reference and queue-ramp notebooks | Third-party feature/extractor pipeline and attribution credits retained | Previously blocked GLM shard provenance; no raw scoring |
| Sibling Odds / Fable return | Sibling-odds and queue-ramp forks | Public decisions introduced/credited to upstream authors | Batch and calibration behavior remains separate research |
| Class-tagged GPT likelihood | `clm_member.py`, shared with lineup | Notebook author’s addition; four GPT classes, Qwen3-4B-Base LoRA r16, 54-feature logistic head | Code inspected; weights not executed |
| Character n-gram lineup | Saved analysis cell in lineup notebook | Notebook author analysis; displayed OOF BA 0.307 | Analysis only; scoring rerun skips it |
| V7 Qwen | LLMPrint production notebook | LLMPrint integration of public Qwen adapters; verified submission 59707527 | Frozen champion, public BA 0.586 |

The module inventory is the machine-readable checksum source. Repeated module filenames across notebooks do not indicate independent models. V8.2 preserves original notebook bytes and extracted third-party notices. Do not move extracted modules into production packages without checking each module's license and retaining upstream attribution.
