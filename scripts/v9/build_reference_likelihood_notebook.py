"""Build the offline, prompt-grouped Qwen reference-likelihood experiment."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle" / "v9_reference_likelihood"
FEATURE_SOURCE = ROOT / "src" / "llmprint" / "v9" / "reference_likelihood.py"


def _cell(source: str, index: int, kind: str = "code") -> dict[str, object]:
    cell: dict[str, object] = {
        "cell_type": kind,
        "id": f"v9-ref-likelihood-{index}",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build() -> None:
    """Write an OOF-only reference-model likelihood evaluation notebook."""
    feature_source = FEATURE_SOURCE.read_text(encoding="utf-8")
    markdown = """# V9 standalone Qwen reference-likelihood evaluation

This diagnostic scores only the official training passages with the unchanged, offline Qwen3-8B-Base. It uses causal next-token likelihood features and a fixed fold-local StandardScaler plus multinomial LogisticRegression. The five folds are `StratifiedGroupKFold`, grouped by `prompt_id`, seed 42. No test input or test labels are read. This is a standalone reference-model experiment; it is not likelihood under any target frontier model and is not fused with V7, which has no aligned OOF probabilities.
"""
    setup = r'''import gc, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import torch
import transformers

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_DISABLED"] = "true"

COMP_ROOT = Path("/kaggle/input/competitions/name-that-llm")
BASE_ROOT = Path("/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1")
EXPECTED_TRAIN_SHA = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "claude-fable-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

TRAIN_PATH = COMP_ROOT / "train.csv"
assert TRAIN_PATH.is_file() and (BASE_ROOT / "config.json").is_file()
assert torch.cuda.is_available(), "Reference-likelihood extraction requires Kaggle GPU"
train_sha = sha256_file(TRAIN_PATH)
assert train_sha == EXPECTED_TRAIN_SHA, f"Unexpected official train file: {train_sha}"
train = pd.read_csv(TRAIN_PATH)
assert len(train)==2699 and train.prompt_id.nunique()==150
assert set(train.model)==set(LABELS)
print("PYTHON",platform.python_version(),"TORCH",torch.__version__,
      "TRANSFORMERS",transformers.__version__,flush=True)
print("TRAIN_SHA256",train_sha,"ROWS",len(train),"GROUPS",train.prompt_id.nunique(),flush=True)
print("GPU",[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],flush=True)
'''
    write_module = "%%writefile /kaggle/working/v9_reference_likelihood.py\n" + feature_source
    extraction = r'''import importlib.util
from transformers import AutoModelForCausalLM, AutoTokenizer

spec=importlib.util.spec_from_file_location("v9_reference_likelihood","/kaggle/working/v9_reference_likelihood.py")
featmod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=featmod
spec.loader.exec_module(featmod)

model_load_start=time.perf_counter()
tokenizer=AutoTokenizer.from_pretrained(str(BASE_ROOT),local_files_only=True)
tokenizer.padding_side="right"
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
max_memory={i:int(torch.cuda.get_device_properties(i).total_memory-3*2**30)
            for i in range(torch.cuda.device_count())}
model=AutoModelForCausalLM.from_pretrained(
    str(BASE_ROOT),dtype=torch.float16,attn_implementation="sdpa",
    device_map="auto",max_memory=max_memory,local_files_only=True,
).eval()
load_seconds=time.perf_counter()-model_load_start
model.config.use_cache=False
if any(p.device.type!="cuda" for p in model.parameters()):
    raise RuntimeError("Reference model was offloaded to CPU; this run expects CUDA-resident weights")

features=np.zeros((len(train),len(featmod.FEATURE_NAMES)),dtype=np.float32)
extract_start=time.perf_counter()
for row_start in range(len(train)):
    text=str(train.iloc[row_start].text if pd.notna(train.iloc[row_start].text) else "")
    encoded=tokenizer(text,add_special_tokens=False,truncation=True,
                      max_length=512,return_tensors="pt")
    encoded={k:v.to(model.get_input_embeddings().weight.device) for k,v in encoded.items()}
    with torch.inference_mode():
        output=model(**encoded,use_cache=False)
        vector=featmod.causal_likelihood_features(
            output.logits,encoded["input_ids"],encoded["attention_mask"]
        )[0]
    features[row_start]=vector.detach().cpu().numpy()
    del encoded,output,vector
    if (row_start+1)%100==0 or row_start+1==len(train):
        print("FEATURES",row_start+1,"/",len(train),"elapsed_s",round(time.perf_counter()-extract_start,1),flush=True)
feature_seconds=time.perf_counter()-extract_start
process_rss_gb=psutil.Process().memory_info().rss/1024**3
vram=[{"allocated_gb":torch.cuda.memory_allocated(i)/1024**3,
       "reserved_gb":torch.cuda.memory_reserved(i)/1024**3,
       "peak_allocated_gb":torch.cuda.max_memory_allocated(i)/1024**3,
       "peak_reserved_gb":torch.cuda.max_memory_reserved(i)/1024**3}
      for i in range(torch.cuda.device_count())]
del model,tokenizer
gc.collect();torch.cuda.empty_cache()
assert np.isfinite(features).all()
'''
    cv = r'''from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

y=np.asarray([LABELS.index(x) for x in train.model],dtype=np.int64)
groups=train.prompt_id.astype(str).to_numpy()
splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
splits=list(splitter.split(features,y,groups=groups))
oof=np.zeros((len(y),len(LABELS)),dtype=np.float64)
fold_ids=np.full(len(y),-1,dtype=np.int8)
fold_metrics=[]
for fold,(fit_idx,val_idx) in enumerate(splits):
    fit_groups=set(groups[fit_idx]);val_groups=set(groups[val_idx])
    assert fit_groups.isdisjoint(val_groups)
    assert set(y[fit_idx])==set(range(len(LABELS)))
    scaler=StandardScaler().fit(features[fit_idx])
    clf=LogisticRegression(C=1.0,class_weight="balanced",max_iter=5000,solver="lbfgs")
    clf.fit(scaler.transform(features[fit_idx]),y[fit_idx])
    fold_p=clf.predict_proba(scaler.transform(features[val_idx]))
    aligned=np.zeros((len(val_idx),len(LABELS)),dtype=np.float64)
    aligned[:,clf.classes_.astype(int)]=fold_p
    assert np.isfinite(aligned).all() and np.allclose(aligned.sum(1),1,atol=1e-8)
    oof[val_idx]=aligned;fold_ids[val_idx]=fold
    fold_metrics.append({"fold":fold,"rows":len(val_idx),"held_prompt_groups":len(val_groups),
                         "balanced_accuracy":balanced_accuracy_score(y[val_idx],aligned.argmax(1)),
                         "macro_f1":f1_score(y[val_idx],aligned.argmax(1),average="macro")})
assert (fold_ids>=0).all()
prediction=oof.argmax(1)
per_class=recall_score(y,prediction,labels=np.arange(18),average=None,zero_division=0)
confidence=oof.max(1);correct=(prediction==y).astype(float);ece=0.0
for low in np.linspace(0,1,11)[:-1]:
    selected=(confidence>=low)&(confidence<(low+0.1) if low<0.9 else confidence<=1.0)
    if selected.any(): ece+=selected.mean()*abs(correct[selected].mean()-confidence[selected].mean())
onehot=np.eye(18,dtype=np.float64)[y]
group_values=np.unique(groups)
rng=np.random.default_rng(2026)
bootstrap_ba=[]
rows_by_group={g:np.flatnonzero(groups==g) for g in group_values}
for _ in range(1000):
    sampled=rng.choice(group_values,size=len(group_values),replace=True)
    sample_idx=np.concatenate([rows_by_group[g] for g in sampled])
    bootstrap_ba.append(balanced_accuracy_score(y[sample_idx],prediction[sample_idx]))
word_counts=train.text.fillna("").astype(str).str.split().str.len().to_numpy()
length_bins=pd.qcut(word_counts,4,labels=False,duplicates="drop")
length_metrics=[]
for bin_id in sorted(np.unique(length_bins)):
    mask=length_bins==bin_id
    length_metrics.append({"quartile":int(bin_id),"rows":int(mask.sum()),
                           "balanced_accuracy":balanced_accuracy_score(y[mask],prediction[mask])})
metrics={"rows":len(y),"classes":18,"groups":len(np.unique(groups)),
         "folds":fold_metrics,"balanced_accuracy":balanced_accuracy_score(y,prediction),
         "macro_f1":f1_score(y,prediction,average="macro"),
         "log_loss":log_loss(y,oof,labels=np.arange(18)),
         "multiclass_brier":np.mean(np.sum((oof-onehot)**2,axis=1)),"ece_10_bin":ece,
         "group_bootstrap_95_ba":np.quantile(bootstrap_ba,[0.025,0.975]).tolist(),
         "length_quartiles":length_metrics,
         "feature_names":list(featmod.FEATURE_NAMES),"C":1.0,"seed":42,
         "official_train_sha256":train_sha,"v7_fusion":False,
         "load_seconds":load_seconds,"feature_extraction_seconds":feature_seconds,
         "process_rss_gb":process_rss_gb,"gpu_memory":vram}
Path("/kaggle/working").mkdir(exist_ok=True)
np.savez_compressed("/kaggle/working/v9_reference_likelihood_oof.npz",
    ids=train.id.astype(str).to_numpy(),labels=np.asarray(LABELS),features=features,
    probabilities=oof,fold_ids=fold_ids,groups=groups)
Path("/kaggle/working/v9_reference_likelihood_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
pd.DataFrame({"model":LABELS,"recall":per_class}).to_csv("/kaggle/working/v9_reference_likelihood_per_class.csv",index=False)
pd.DataFrame(fold_metrics).to_csv("/kaggle/working/v9_reference_likelihood_folds.csv",index=False)
print("REFERENCE_LIKELIHOOD_METRICS",json.dumps(metrics,sort_keys=True),flush=True)
print("CONFUSION_MATRIX",confusion_matrix(y,prediction,labels=np.arange(18)).tolist(),flush=True)
'''
    notebook = {
        "cells": [
            _cell(markdown, 0, "markdown"),
            _cell(setup, 1),
            _cell(write_module, 2),
            _cell(extraction, 3),
            _cell(cv, 4),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference_likelihood_v9.ipynb").write_text(
        json.dumps(notebook, indent=1), encoding="utf-8"
    )
    metadata = {
        "id": "fad1928/llmprint-v9-reference-likelihood",
        "title": "LLMPrint V9 Reference Likelihood OOF",
        "code_file": "reference_likelihood_v9.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"],
    }
    (OUT / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
