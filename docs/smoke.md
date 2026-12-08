# Reproduce the smoke sprint

From the repository root, activate the project environment and install the editable package with the developer extras. If the environment already has the dependencies, set `PYTHONPATH=src` in the shell to run directly from the checkout. Place official train, example test, and sample submission under `data/raw`.

```sh
python scripts/audit.py
python scripts/create_folds.py
python scripts/eda.py
python scripts/train.py --config configs/experiments/smoke_fast.yaml
python scripts/train.py --config configs/experiments/smoke_dense.yaml
python scripts/train.py --config configs/experiments/smoke_lexical.yaml
python scripts/train.py --config configs/experiments/smoke_trees_retry.yaml
python scripts/tune.py
python scripts/evaluate.py
python scripts/train.py --config configs/experiments/smoke_lexical.yaml --final fused
python scripts/robustness.py fused
python scripts/predict.py --text "Example passage."
python scripts/submit.py
python scripts/benchmark.py
python scripts/package_kaggle.py
python -m pytest
```

Run the optional frozen experiment with `scripts/train.py --config configs/experiments/smoke_frozen.yaml` and the two-epoch GPU pilot with `scripts/transformer_pilot.py`. Both require the pinned MiniLM snapshot in the local Hugging Face hub cache or in `LLMPRINT_MINILM_DIR`. Configure Hugging Face offline mode if running these tools on an internet-enabled machine.

`artifacts/oof_predictions` stores class-ordered probabilities and matching metadata with the effective configuration, train fingerprint, fold scores, times, and artifact sizes. `artifacts/checkpoints` stores fold checkpoints and the full-data bundle. Sample-level data, prediction files, and fitted artifacts are local and ignored by Git. The registry records each experiment attempt. Identical input, configuration, and source fingerprints reuse completed checkpoints.

The model fit uses only passage text. Character windows retain repeated whitespace, case, and punctuation. Word tokenization retains case and punctuation but treats whitespace as a token boundary. The selected fusion adds fold-scaled dense stylometry at weight 0.04. Regex sentence counts and readability are approximations. Normalized punctuation counts, Unicode categories, formatting, function words, lexical diversity, and length are documented by the [feature extractor](../src/llmprint/features/stylometry.py).

For a private offline Kaggle input, extract `artifacts/submissions/smoke_kaggle.zip` and provide the extracted `src` tree, fitted Joblib, and runtime version record. Attach the official competition dataset and the private model input. Match the NumPy, SciPy, and scikit-learn versions in `runtime.json` when loading the trusted artifact. Run [the submission notebook](../kaggle/submission.ipynb) with internet disabled. The selected artifact uses classical CPU inference and requires no encoder weights. The notebook finds the mounted test data and validates every generated ID and label after reading the Parquet back.

Use `python scripts/rehearse.py <notebook-path>` to run a notebook locally in a fresh kernel. Local results cover the interactive example file. A Kaggle scoring-environment run remains a separate verification step.
