# V6 acquisition runbook

Use the official Kaggle CLI on an authenticated account. Search results, metadata, and downloaded public files live under ignored data/external/v6. Already-present sources are read from their historical local paths. The download script resumes missing files and leaves readable cached files in place. Check publication metadata and sizes before refreshing an existing release.

From the repository root, with Python dependencies active and src on PYTHONPATH, run discover_external_datasets.py, download_external_datasets.py, audit_external_datasets.py, build_v6_corpus.py, v6_global_near.py and v6_domain_shift.py in order. Bootstrap the Open Pool download first so its source registry can feed discovery. Final publication files are local Parquets with SHA-256 evidence. Raw public files and exact examples stay outside version control.

No publisher script is executed. Restricted, inaccessible, ambiguously licensed, and unverifiable data stays outside the training corpus.

The audit uses DuckDB, PyArrow, pandas and scikit-learn. The optional domain-shift pass additionally uses the existing frozen LUSR checkpoint via PyTorch and Transformers. Its source diagnostic is class-matched, leave-one-out nearest-neighbor comparison and requires no learned attribution head.
