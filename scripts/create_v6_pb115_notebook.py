"""Build a private, offline Kaggle diagnostic for PB115 likelihood features."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path("kaggle/v6_pb115_diag")
NOTEBOOK = ROOT / "pb115_diagnostic.ipynb"

SOURCE = r'''
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
DATA = Path("/kaggle/input/datasets/lumibee/ntl-prefixb-full-115")
TRAIN = Path("/kaggle/input/competitions/name-that-llm/train.csv")
assert TRAIN.is_file(), f"Missing official training file: {TRAIN}"
assert (DATA / "paired_token_features.parquet").is_file(), f"Missing PB115 features: {DATA}"

train = pd.read_csv(TRAIN)
assert set(["id", "prompt_id", "text", "model"]).issubset(train.columns)
assert set(train.model).issubset(CLASSES)
paired_path = DATA / "paired_token_features.parquet"
features = pd.read_parquet(paired_path)
flash = pd.read_csv(DATA / "flash_features.csv", usecols=["id"])
glm = pd.read_csv(DATA / "glm53_features.csv", usecols=["id"])
for ids in (flash.id, glm.id):
    assert np.array_equal(ids.astype(str).to_numpy(), train.id.astype(str).to_numpy()), "PB115 ID/order mismatch"
assert len(features) == len(train) and np.isfinite(features.to_numpy()).all()
assert features.shape[1] == 61

y_all = pd.Index(CLASSES).get_indexer(train.model)
glm_labels = ["glm-5.3", "glm-5.3-flash"]
glm_y = pd.Index(glm_labels).get_indexer(train.model)
glm_mask = glm_y >= 0
x = features.to_numpy(dtype=np.float64)
predictions = np.full(len(train), -1, dtype=np.int64)
pair_predictions = np.full(len(train), -1, dtype=np.int64)
fold_ids = np.full(len(train), -1, dtype=np.int64)
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=571)
for fold, (fit_ids, held_ids) in enumerate(folds.split(x, y_all, groups=train.prompt_id)):
    assert not (set(train.prompt_id.iloc[fit_ids]) & set(train.prompt_id.iloc[held_ids]))
    all_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=571),
    )
    all_model.fit(x[fit_ids], y_all[fit_ids])
    predictions[held_ids] = all_model.predict(x[held_ids])
    pair_fit = fit_ids[glm_mask[fit_ids]]
    pair_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=571),
    )
    pair_model.fit(x[pair_fit], glm_y[pair_fit])
    pair_predictions[held_ids] = pair_model.predict(x[held_ids])
    fold_ids[held_ids] = fold

assert (predictions >= 0).all() and (pair_predictions >= 0).all() and (fold_ids >= 0).all()
conditional = balanced_accuracy_score(glm_y[glm_mask], pair_predictions[glm_mask])
full = balanced_accuracy_score(y_all, predictions)
result = {
    "diagnostic": "PB115 grouped-CV feature reproduction; not a competition submission",
    "rows": len(train),
    "feature_count": int(features.shape[1]),
    "classes": len(CLASSES),
    "prompt_groups": int(train.prompt_id.nunique()),
    "folds": 5,
    "fold_seed": 571,
    "full_18_class_ba": float(full),
    "glm_pair_conditional_ba": float(conditional),
    "runtime_python": platform.python_version(),
    "runtime_scikit_learn": sklearn.__version__,
    "paired_feature_sha256": hashlib.sha256(paired_path.read_bytes()).hexdigest(),
    "fold_group_overlap": 0,
}
out = Path("/kaggle/working/pb115_diagnostic_result.json")
out.write_text(json.dumps(result, indent=2) + "\n")
pd.DataFrame({"id": train.id, "fold": fold_ids, "label_index": y_all, "pred_index": predictions}).to_parquet(
    "/kaggle/working/pb115_oof.parquet", index=False
)
print(json.dumps(result, indent=2), flush=True)
readback = json.loads(out.read_text())
assert readback["rows"] == len(train) and readback["fold_group_overlap"] == 0
assert len(pd.read_parquet("/kaggle/working/pb115_oof.parquet")) == len(train)
print("PB115 diagnostic output validated", flush=True)
'''.strip()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    book = nbformat.v4.new_notebook()
    book.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    book.cells = [
        nbformat.v4.new_markdown_cell(
            "# LLMPrint V6 — PB115 likelihood diagnostic\n\n"
            "Offline grouped-CV reproduction of the public paired GLM likelihood features. "
            "This is a private research diagnostic and does not create or submit competition predictions."
        ),
        nbformat.v4.new_code_cell(SOURCE),
    ]
    nbformat.validate(book)
    nbformat.write(book, NOTEBOOK)
    metadata = {
        "id": "fad1928/llmprint-v6-pb115-likelihood-diagnostic",
        "title": "LLMPrint V6 PB115 Likelihood Diagnostic",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_sources": ["lumibee/ntl-prefixb-full-115"],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
    }
    (ROOT / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(NOTEBOOK, flush=True)


if __name__ == "__main__":
    main()
