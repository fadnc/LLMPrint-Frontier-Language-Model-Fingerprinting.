# V2 and V2.1 artifact provenance

The original V2 notebook and ZIP were available locally. The workspace, refs and reflog contained no V2.1 notebook, repaired ZIP, or repair commit. The supplied V2.1 log identifies only the recipe name, a refit, and the LUSR revision. Those strings are shared by the original release, so the log cannot establish which source was imported or which artifact was attached.

| Original artifact | SHA-256 |
|---|---|
| `kaggle/submission_v2.ipynb` | `0a863958b81d6bce411815349fc1e8de4b2c230596b54723b2cfb4dbc877fd8e` |
| `artifacts/v2/submissions/llmprint_v2_kaggle.zip` | `fe663fdb5a354dbda14b820a73ae1fbb7f4eacc87363bf9761296ad0d40bd134` |
| Archived `release_v2.json` | `5b84be5a3383856e6fdeaa74a9ede16d6a40f5299a770246c66798d13a600509` |
| Archived `v2_final.joblib` | `09c7a8291979731219df63cf2f9c853697bd3ad01ff5b3e570a1991eb165b53b` |

The original ZIP's inference, context, and LUSR source bytes matched the checkout. Its recipe matched the unpacked release, including four component names, geometric aggregation, and reranking strength 3. Its notebook recursively searched Kaggle inputs for matching release JSON and competition-like CSV directories. Multiple complete releases caused an explicit error. One stale complete release could be accepted silently. A previously imported Python module could also bypass a change to `sys.path`. These are confirmed failure modes in the original path. There is no evidence identifying either as the hidden-test failure.

V2.2 fixes the release and official input paths, rejects already-imported project modules, pins each manifest digest before importing code, verifies each relevant file, and prints the imported source paths and checksums. Source is copied directly from the source commit recorded in the new manifests. [Full hashes and recipe](artifact_checksums.json)
