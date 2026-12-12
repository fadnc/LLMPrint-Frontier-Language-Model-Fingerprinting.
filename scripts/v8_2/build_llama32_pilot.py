"""Build a private Kaggle pilot for an official-only Llama 3.2 reader."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle" / "v8_2_llama32_pilot"
NOTEBOOK = OUT / "llama32_official_only_pilot.ipynb"
METADATA = OUT / "kernel-metadata.json"


CELLS = [
    nbformat.v4.new_markdown_cell(
        """# V8.2 Llama 3.2 official-only reader pilot

This private diagnostic attaches the competition training data and the unchanged, revision-pinned Llama 3.2 3B cut-base `m01`. It trains one fixed-epoch, prompt-grouped fold using official competition rows only, reports one held-fold metric, and runs genuine inference on the visible test input. It does not use CL5 trained checkpoints, external passages, validation-based checkpoint selection, or create a competition submission. The base license notice is in the attached dataset's `ntl_bases/m01/LICENSE_NOTE.txt`; the output model identifier is recorded as `Llama-LLMPrint-V8.2-pilot`.

The fold result is exploratory (one of five folds) and is not used to tune or promote a candidate. Internet access is disabled."""
    ),
    nbformat.v4.new_code_cell(
        """from pathlib import Path
import json, os, random, time
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

SEED = 42
MAX_LENGTH = 192
EPOCHS = 1
BATCH_SIZE = 2
GRAD_ACCUM = 8
LR = 1e-4
FOLD = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
assert torch.cuda.is_available(), 'This diagnostic requires a Kaggle GPU'
device = torch.device('cuda:0')
print({'python': __import__('sys').version, 'torch': torch.__version__, 'transformers': transformers.__version__, 'gpu': torch.cuda.get_device_name(0), 'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)})

data_candidates = [Path('/kaggle/input/competitions/name-that-llm'), Path('/kaggle/input/name-that-llm')]
data_dir = next((p for p in data_candidates if (p / 'train.csv').is_file()), None)
assert data_dir is not None, 'Competition train.csv not mounted'
train = pd.read_csv(data_dir / 'train.csv', dtype={'id': str}).fillna({'text': ''})
test = pd.read_csv(data_dir / 'test.csv', dtype={'id': str}).fillna({'text': ''})
classes = sorted(train['model'].unique().tolist())
class_to_id = {name: i for i, name in enumerate(classes)}
y = train['model'].map(class_to_id).to_numpy(np.int64)
groups = train['prompt_id'].astype(str).to_numpy()
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(splitter.split(train['text'], y, groups))
fit_idx, val_idx = folds[FOLD]
assert not set(groups[fit_idx]) & set(groups[val_idx])
assert set(y[val_idx]) == set(range(len(classes))), 'Validation fold lacks a class'
print({'train_rows': len(train), 'test_rows': len(test), 'classes': len(classes), 'fit_rows': len(fit_idx), 'validation_rows': len(val_idx), 'held_prompt_groups': len(set(groups[val_idx])), 'prompt_overlap': 0})

model_info = {
    'repo': 'unsloth/Llama-3.2-3B',
    'revision': 'd4446454d87d51aa42e1fb174f25acc5f8762331',
    'start': 11,
    'end': 14,
    'hidden_size': 3072,
}
base_roots = [Path('/kaggle/input/datasets/aikhmelnytskyy/name-that-llm-cl5-bases-cpu-dataset/ntl_bases/m01'), Path('/kaggle/input/name-that-llm-cl5-bases-cpu-dataset/ntl_bases/m01')]
base_dir = next((p for p in base_roots if (p / 'base_info.json').is_file()), None)
if base_dir is None:
    matches = list(Path('/kaggle/input').rglob('base_info.json'))
    matches = [p.parent for p in matches if p.parent.name == 'm01']
    base_dir = matches[0] if len(matches) == 1 else None
assert base_dir is not None, 'Pinned Llama cut-base m01 not mounted'
base_manifest = json.loads((base_dir / 'base_info.json').read_text())
assert base_manifest['repo'] == model_info['repo']
assert base_manifest['revision'] == model_info['revision']
assert (base_dir / 'LICENSE_NOTE.txt').is_file()
print({'base_dir': str(base_dir), 'base_revision': base_manifest['revision'], 'base_license_note': (base_dir / 'LICENSE_NOTE.txt').read_text().strip()})

tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'
config = AutoConfig.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
text_config = config.text_config if hasattr(config, 'text_config') else config
text_config.num_hidden_layers = model_info['end']
text_config.use_cache = False
if getattr(text_config, 'layer_types', None) is not None:
    text_config.layer_types = text_config.layer_types[:model_info['end']]
model = AutoModel.from_pretrained(base_dir, config=config, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16, low_cpu_mem_usage=True).to(device).eval()
assert hasattr(model, 'layers') and len(model.layers) == model_info['end'], 'Unexpected Llama layer layout'
for parameter in model.parameters():
    parameter.requires_grad_(False)
for layer in model.layers[model_info['start']:model_info['end']]:
    layer.to(dtype=torch.float32)
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
model.norm.to(dtype=torch.float32)
for parameter in model.norm.parameters():
    parameter.requires_grad_(True)

class Head(nn.Module):
    def __init__(self, hidden_size: int, n_classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.output = nn.Linear(hidden_size, n_classes)
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(self.norm(values)))

head = Head(model_info['hidden_size'], len(classes)).to(device)
class TextRows(Dataset):
    def __init__(self, frame: pd.DataFrame, indices: np.ndarray) -> None:
        self.texts = frame.iloc[indices]['text'].astype(str).tolist()
        self.labels = frame.iloc[indices]['model'].map(class_to_id).to_numpy(np.int64) if 'model' in frame.columns else None
    def __len__(self) -> int:
        return len(self.texts)
    def __getitem__(self, index: int) -> tuple[list[int], int]:
        ids = tokenizer(self.texts[index], truncation=True, max_length=MAX_LENGTH, add_special_tokens=True)['input_ids']
        return ids, int(self.labels[index]) if self.labels is not None else -1

def collate(rows):
    ids = [torch.tensor(row[0], dtype=torch.long) for row in rows]
    batch = tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt')
    return batch['input_ids'].to(device), batch['attention_mask'].to(device), torch.tensor([row[1] for row in rows], dtype=torch.long, device=device)

loader = DataLoader(TextRows(train, fit_idx), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=0)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler('cuda')
loss_fn = nn.CrossEntropyLoss()
optimizer.zero_grad(set_to_none=True)
started = time.time(); model.train(); head.train(); running_loss = 0.0
for step, (input_ids, attention_mask, labels) in enumerate(loader, start=1):
    with torch.autocast('cuda', dtype=torch.float16):
        output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        mask = attention_mask.unsqueeze(-1).to(output.last_hidden_state.dtype)
        pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        logits = head(pooled.float())
        loss = loss_fn(logits, labels) / GRAD_ACCUM
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise FloatingPointError(f'Non-finite train logits/loss at step {step}')
    scaler.scale(loss).backward()
    running_loss += float(loss.detach()) * GRAD_ACCUM
    if step % GRAD_ACCUM == 0 or step == len(loader):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), 1.0)
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
    if step % 100 == 0:
        print({'step': step, 'steps': len(loader), 'mean_loss_so_far': round(running_loss / step, 5), 'elapsed_s': round(time.time() - started), 'peak_vram_gb': round(torch.cuda.max_memory_reserved() / 1e9, 2)})
model.eval(); head.eval()

@torch.inference_mode()
def predict(frame: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    dataset = TextRows(frame, indices)
    inference_loader = DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate, num_workers=0)
    outputs = []
    for input_ids, attention_mask, _ in inference_loader:
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
            mask = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
            pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
            logits = head(pooled.float())
        outputs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, len(classes)), np.float32)

val_prob = predict(train, val_idx)
assert val_prob.shape == (len(val_idx), len(classes)) and np.isfinite(val_prob).all()
assert np.allclose(val_prob.sum(1), 1.0, atol=1e-5)
val_y = y[val_idx]
metrics = {
    'model_name': 'Llama-LLMPrint-V8.2-pilot',
    'base_repo': model_info['repo'],
    'base_revision': model_info['revision'],
    'official_train_sha256': __import__('hashlib').sha256((data_dir / 'train.csv').read_bytes()).hexdigest(),
    'seed': SEED,
    'fold': FOLD,
    'fold_method': 'StratifiedGroupKFold(5, shuffle=True, random_state=42), grouped by prompt_id',
    'fit_rows': int(len(fit_idx)),
    'validation_rows': int(len(val_idx)),
    'held_groups': int(len(set(groups[val_idx]))),
    'prompt_overlap': 0,
    'epochs_fixed': EPOCHS,
    'batch_size': BATCH_SIZE,
    'gradient_accumulation': GRAD_ACCUM,
    'max_length': MAX_LENGTH,
    'final_training_loss_per_batch': running_loss / max(1, len(loader)),
    'balanced_accuracy': float(balanced_accuracy_score(val_y, val_prob.argmax(1))),
    'macro_f1': float(f1_score(val_y, val_prob.argmax(1), average='macro')),
    'classes': classes,
    'validation_indices': val_idx.tolist(),
    'training_seconds': round(time.time() - started, 3),
    'peak_vram_allocated_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3),
    'peak_vram_reserved_gb': round(torch.cuda.max_memory_reserved() / 1e9, 3),
    'peak_cpu_rss_gb': round(__import__('psutil').Process().memory_info().rss / 1e9, 3),
    'external_training_passages': 0,
    'checkpoint_selection_on_validation': False,
    'competition_submission_created': False,
}
output_dir = Path('/kaggle/working/v8_2_llama32_pilot'); output_dir.mkdir(exist_ok=True)
(output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
np.savez_compressed(output_dir / 'validation_probabilities.npz', indices=val_idx, probabilities=val_prob, labels=np.asarray(classes))
print(json.dumps({k: metrics[k] for k in ['balanced_accuracy', 'macro_f1', 'validation_rows', 'held_groups', 'training_seconds', 'peak_vram_allocated_gb', 'peak_vram_reserved_gb', 'peak_cpu_rss_gb']}, indent=2))

# Genuine inference on the visible competition test input (normally one row interactively).
test_prob = predict(test, np.arange(len(test)))
assert test_prob.shape == (len(test), len(classes)) and np.isfinite(test_prob).all()
assert np.allclose(test_prob.sum(1), 1.0, atol=1e-5)
np.savez_compressed(output_dir / 'visible_test_probabilities.npz', ids=test['id'].astype(str).to_numpy(), probabilities=test_prob, labels=np.asarray(classes))
print({'visible_test_inference_rows': len(test), 'probability_shape': list(test_prob.shape), 'all_rows_normalized': bool(np.allclose(test_prob.sum(1), 1.0, atol=1e-5))})"""
    ),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.v4.new_notebook(cells=CELLS)
    notebook.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
    )
    nbformat.write(notebook, NOTEBOOK)
    metadata = {
        "id": "fad1928/llmprint-v8-2-llama32-official-only-pilot",
        "title": "LLMPrint V8-2 Llama32 Official Only Pilot",
        "code_file": NOTEBOOK.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["nlp", "llmprint", "llama"],
        "dataset_sources": ["aikhmelnytskyy/name-that-llm-cl5-bases-cpu-dataset"],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": [],
    }
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(NOTEBOOK)
    print(METADATA)


if __name__ == "__main__":
    main()
