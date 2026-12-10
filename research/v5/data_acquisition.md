# Data acquisition

Supply the official competition data through the existing repository data layout. Fetch the new external source with the official Kaggle CLI. Keep its labels and text out of Git.

```powershell
$env:PYTHONPATH = "src"
kaggle datasets download -d prvsiyan/prvsiyans-extended-name-that-llm-dataset -f README.md -p artifacts/v5/source-audit
kaggle datasets download -d prvsiyan/prvsiyans-extended-name-that-llm-dataset -f passages.csv -p artifacts/v5/source-audit
kaggle datasets download -d prvsiyan/prvsiyans-extended-name-that-llm-dataset -f prompts.csv -p artifacts/v5/source-audit
kaggle datasets download -d prvsiyan/prvsiyans-extended-name-that-llm-dataset -f provenance_summary.json -p artifacts/v5/source-audit
python scripts/v5_external_audit.py
```

Compare the downloaded hashes and lockfile against the recorded cohort before reopening an evaluation. The official Claude training resource supplies the reference prompt strings and screened responses. Route verification is publisher-attested.

[External audit](../../reports/v5/external_data_audit.md)
