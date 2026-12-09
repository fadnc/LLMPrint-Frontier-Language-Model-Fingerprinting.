# Kaggle V2.2 deployment and diagnosis

Use release **llmprint-v2.2-r1**. Create private inputs manually with the following directory layouts and attach the official Name That LLM competition data. Keep notebook internet access disabled.

| Kaggle input slug | Directory at its root | Local source directory |
|---|---|---|
| `llmprint-v22-lexical` | `lexical_release/` | `artifacts/v2_2/lexical_release/` |
| `llmprint-v22-neural` | `neural_release/` | `artifacts/v2_2/neural_release/` |
| `llmprint-v22-full` | `full_release/` | `artifacts/v2_2/full_release/` |

Each directory starts with a byte-pinned `manifest.json`. The lexical shard contains Python source and both fitted lexical classifiers. The neural shard contains LUSR weights, tokenizer, and the two style heads. The full shard contains the fitted topic vectorizer. The release includes separate prebuilt scikit-learn 1.6.1 and 1.7.1 slots. No official training passages or training embeddings are shipped. Maintain the directories and manifest bytes as built.

The local directories are approximately 69 MiB for lexical, 481 MiB for neural, and 0.6 MiB for full. Reuse each dataset across notebooks.

The generated notebooks assume the paths in the first code cell, for example `/kaggle/input/llmprint-v22-neural/neural_release`. If your Kaggle data panel shows an owner-qualified mount, copy its exact full directory path into the `KAGGLE_RELEASES` dictionary. Retain the pinned manifest digests and restart the kernel before execution. The notebooks use the official competition path `/kaggle/input/competitions/name-that-llm/test.csv` for prediction. Only the diagnostic notebook reads official `train.csv` and it reads only the text column. All writes go to `/kaggle/working`.

| Notebook | Attach these V2.2 inputs | Accelerator |
|---|---|---|
| `debug_v2_runtime.ipynb` | lexical, neural, full | GPU recommended |
| `submission_v2a_lexical.ipynb` | lexical | CPU |
| `submission_v2b_lusr.ipynb` | lexical, neural | GPU recommended |
| `submission_v2c_independent.ipynb` | lexical, neural | GPU recommended |
| `submission_v2d_full.ipynb` | lexical, neural, full | GPU recommended |

Run the debug notebook as an ordinary Kaggle notebook, before any competition submission. Inspect its saved stage CSV and confirm all six batch sizes completed. Submit A first. Advance to B, C and D only after the previous variant returns a hidden-test score. This progression isolates transformer initialization, the contrastive head, and global reranking in that order. The diagnostic notebook has no competition submission cell.

Each production notebook validates exact ID order, uniqueness, official labels, string ID representation as used by V1, and Parquet readback. It writes `/kaggle/working/submission.parquet`. Logs identify loaded source files, all shard hashes, dependency versions, and stage timings. Unsupported scikit-learn versions stop before Joblib object loading. If the scoring image uses such a version, build and validate an additional compatible slot offline. Python 3.13 and the Kaggle image need actual platform verification. The local 1.6.1 and 1.7.1 tests used Python 3.12.

## Local reproduction

From the repository root, with dependencies available and the three built shards present:

```sh
python scripts/v22_run.py --variant A --output artifacts/v2_2/check_a
python scripts/v22_run.py --variant D --output artifacts/v2_2/check_d
python scripts/v22_run.py --sizes 3 100 1000 2699 4000 6000 --output artifacts/v2_2/diagnostics
```

Use a fresh diagnostic output directory for repeat profile runs so old stage timings are not included. A matching-version fitted bundle can be split into shards with `scripts/build_v22.py` under that version. Run `scripts/build_v22.py --finalize` from the release source commit to generate manifests and pinned notebooks.
