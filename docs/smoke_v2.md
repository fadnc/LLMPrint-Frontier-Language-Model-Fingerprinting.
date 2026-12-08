# LLMPrint V2 runbook

V1 remains on `smoke` at tag `v0.1-kaggle-0348`. V2 stores data-derived files in ignored `data/processed/v2` and `artifacts/v2` trees, and measurements under `reports/v2`. From the checkout root, install the project or set `PYTHONPATH=src`, then use a Python environment with the project's core dependencies and the relevant modeling extras.

```sh
python scripts/audit_v2.py
python scripts/reproduce_v2.py
python scripts/transfer_v2.py
python scripts/domain_v2.py
python scripts/embed_v2.py
python scripts/train_v2.py lusr lexical dense
python scripts/contrastive_v2.py
python scripts/specialists_v2.py
python scripts/rerank_v2.py
python scripts/evaluate_v2.py
python scripts/robustness_v2.py rerank_extended_geometric_strength3
python scripts/release_v2.py rerank_extended_geometric_strength3
python scripts/rehearse.py kaggle/submission_v2.ipynb
python -m pytest
```

For LUSR, place revision `ab7852825ad1be40112bbfdaf1f9e2315a1727b7` of `rrivera1849/LUSR` in `artifacts/v2/embeddings/lusr`, including tokenizer files, config and safetensors. The encoder loads local files only and can use CUDA or CPU. Run the separately reported tail-layer fine-tuning pilot with `python scripts/transformer_v2.py`. The CPU candidate command is also available for the dense, contextual and lexical classifiers under the V2 experiment config.

The same five official folds used by V1 govern all primary comparisons. OOF matrices include the exact 18-class order. Use [the external data audit](../reports/v2/external_data_audit.md) for source terms and [the Kaggle guide](KAGGLE_V2_SUBMISSION_GUIDE.md) for packaging and runtime.
