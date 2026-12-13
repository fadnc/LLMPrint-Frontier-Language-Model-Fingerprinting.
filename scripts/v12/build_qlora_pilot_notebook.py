"""Create an official-only, one-outer-fold QLoRA pilot for Kaggle GPU."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle/v12_qlora_pilot"
CLASSES = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8",
    "claude-opus-5", "claude-sonnet-5", "qwen3.8-max", "glm-5.3",
    "glm-5.3-flash", "kimi-k3",
]


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.v4.new_notebook()
    notebook.metadata.update(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        }
    )
    notebook.cells = [
        nbformat.v4.new_markdown_cell(
            "# V12-C01: Qwen3-8B QLoRA grouped-fold pilot\n\n"
            "Official training data only; one outer prompt-grouped fold is held untouched "
            "until inner-group checkpoint selection completes. This is a pilot, not a full "
            "five-fold OOF result. No test labels or external generated text are loaded."
        ),
        nbformat.v4.new_code_cell(
            "# Install the pinned, MIT-licensed wheel from a private Kaggle input; internet stays disabled.\n"
            "import glob, os, subprocess, sys\n"
            "wheel_paths=glob.glob('/kaggle/input/**/bitsandbytes-0.51.0-*.whl',recursive=True)\n"
            "assert len(wheel_paths)==1, f'Expected one pinned wheel, got {wheel_paths}'\n"
            "# This pinned official wheel includes the CUDA 13.0 native binary.\n"
            "subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',wheel_paths[0]],check=True)\n"
            "import torch, bitsandbytes as _bnb\n"
            "assert torch.cuda.is_available()\n"
            "_probe=torch.randn((64,64),device='cuda',dtype=torch.float16); _q,_state=_bnb.functional.quantize_4bit(_probe,quant_type='nf4'); assert torch.isfinite(_q).all()\n"
            "del _probe,_q,_state; torch.cuda.empty_cache()\n"
            "print('bitsandbytes',_bnb.__version__,'native CUDA NF4 op passed; torch CUDA',torch.version.cuda)\n"
            "import gc, hashlib, json, os, time, warnings\n"
            "from pathlib import Path\n"
            "import numpy as np, pandas as pd, psutil, torch\n"
            "from datasets import Dataset\n"
            "from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training\n"
            "from sklearn.metrics import balanced_accuracy_score, f1_score\n"
            "from sklearn.model_selection import StratifiedGroupKFold\n"
            "from transformers import (AutoModelForSequenceClassification, AutoTokenizer, "
            "BitsAndBytesConfig, DataCollatorWithPadding, EarlyStoppingCallback, Trainer, "
            "TrainingArguments)\n"
            f"CLASSES={CLASSES!r}\n"
            "TRAIN=Path('/kaggle/input/competitions/name-that-llm/train.csv')\n"
            "BASE=Path('/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1')\n"
            "OUT=Path('/kaggle/working/v12_qlora'); OUT.mkdir(parents=True,exist_ok=True)\n"
            "MAX_LEN=384; OUTER_SEED=42; INNER_SEED=1212; MAX_EPOCHS=3\n"
            "EXPECTED_SHA='40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707'\n"
            "REVISION='49e3418fbbbca6ecbdf9608b4d22e5a407081db4'\n"
            "assert torch.cuda.is_available() and torch.cuda.device_count()>=1\n"
            "print('GPU:',torch.cuda.get_device_name(0),'count:',torch.cuda.device_count())"
        ),
        nbformat.v4.new_code_cell(
            "def sha256(path):\n"
            " h=hashlib.sha256()\n"
            " with open(path,'rb') as f:\n"
            "  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)\n"
            " return h.hexdigest()\n"
            "frame=pd.read_csv(TRAIN,dtype={'id':str,'prompt_id':str})\n"
            "assert sha256(TRAIN)==EXPECTED_SHA and len(frame)==2699\n"
            "assert set(frame.model)==set(CLASSES) and frame.id.is_unique\n"
            "y=pd.Index(CLASSES).get_indexer(frame.model).astype(np.int64); groups=frame.prompt_id.to_numpy()\n"
            "outer_cv=StratifiedGroupKFold(5,shuffle=True,random_state=OUTER_SEED)\n"
            "outer_train,outer_val=next(outer_cv.split(np.zeros(len(y)),y,groups))\n"
            "assert not set(groups[outer_train]) & set(groups[outer_val])\n"
            "inner_cv=StratifiedGroupKFold(5,shuffle=True,random_state=INNER_SEED)\n"
            "inner_tr,inner_eval=next(inner_cv.split(np.zeros(len(outer_train)),y[outer_train],groups[outer_train]))\n"
            "train_idx=outer_train[inner_tr]; eval_idx=outer_train[inner_eval]\n"
            "assert not set(groups[train_idx]) & set(groups[eval_idx])\n"
            "assert not set(groups[outer_train]) & set(groups[outer_val])\n"
            "for idx in (train_idx,eval_idx,outer_val): assert set(y[idx])==set(range(18))\n"
            "print('outer train/held:',len(outer_train),len(outer_val),'inner train/eval:',len(train_idx),len(eval_idx),'prompts:',len(np.unique(groups)))\n"
            "tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)\n"
            "if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token\n"
            "tokenizer.padding_side='right'\n"
            "def make_dataset(indices):\n"
            " texts=frame.text.iloc[indices].astype(str).tolist()\n"
            " enc=tokenizer(texts,truncation=True,max_length=MAX_LEN,padding=False)\n"
            " return Dataset.from_dict({'input_ids':enc['input_ids'],'attention_mask':enc['attention_mask'],'labels':y[indices].tolist()})\n"
            "train_ds=make_dataset(train_idx); eval_ds=make_dataset(eval_idx); outer_ds=make_dataset(outer_val)\n"
            "collator=DataCollatorWithPadding(tokenizer=tokenizer,pad_to_multiple_of=8)"
        ),
        nbformat.v4.new_code_cell(
            "# One GPU avoids unsupported automatic model sharding in Trainer. NF4 + checkpointing controls memory.\n"
            "bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)\n"
            "id2label={i:name for i,name in enumerate(CLASSES)}; label2id={name:i for i,name in id2label.items()}\n"
            "model=AutoModelForSequenceClassification.from_pretrained(BASE,local_files_only=True,trust_remote_code=False,num_labels=18,id2label=id2label,label2id=label2id,problem_type='single_label_classification',pad_token_id=tokenizer.pad_token_id,quantization_config=bnb,torch_dtype=torch.float16,device_map={'':'cuda:0'})\n"
            "assert model.config.num_labels==18\n"
            "model.config.use_cache=False; model.config.pad_token_id=tokenizer.pad_token_id\n"
            "model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)\n"
            "lora=LoraConfig(task_type=TaskType.SEQ_CLS,r=16,lora_alpha=32,lora_dropout=0.05,target_modules=['q_proj','k_proj','v_proj','o_proj'],modules_to_save=['score'])\n"
            "model=get_peft_model(model,lora); model.print_trainable_parameters()\n"
            "def metric_fn(result):\n"
            " logits,labels=result; pred=np.argmax(logits,axis=1)\n"
            " return {'balanced_accuracy':balanced_accuracy_score(labels,pred),'macro_f1':f1_score(labels,pred,average='macro')}\n"
            "args=TrainingArguments(output_dir=str(OUT/'checkpoints'),num_train_epochs=MAX_EPOCHS,per_device_train_batch_size=1,per_device_eval_batch_size=4,gradient_accumulation_steps=16,learning_rate=2e-4,warmup_steps=16,lr_scheduler_type='cosine',weight_decay=.01,max_grad_norm=1.0,fp16=True,bf16=False,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},optim='paged_adamw_8bit',eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,load_best_model_at_end=True,metric_for_best_model='eval_balanced_accuracy',greater_is_better=True,logging_steps=10,report_to='none',remove_unused_columns=True,seed=2407,data_seed=2407,dataloader_num_workers=2)\n"
            "trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=eval_ds,data_collator=collator,compute_metrics=metric_fn,callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])\n"
            "torch.cuda.reset_peak_memory_stats(); start=time.perf_counter(); trainer.train(); train_seconds=time.perf_counter()-start\n"
            "best_eval=trainer.evaluate(eval_dataset=eval_ds)\n"
            "pred_result=trainer.predict(outer_ds); logits=pred_result.predictions.astype(np.float64); logits-=logits.max(1,keepdims=True); probs=np.exp(logits); probs/=probs.sum(1,keepdims=True)\n"
            "val_y=y[outer_val]; val_pred=probs.argmax(1)\n"
            "metrics={'experiment_id':'V12-C01','status':'completed_one_outer_fold_pilot','model':'Qwen3-8B-Base','model_revision':REVISION,'outer_fold':0,'outer_train_rows':len(outer_train),'outer_validation_rows':len(outer_val),'inner_train_rows':len(train_idx),'inner_validation_rows':len(eval_idx),'outer_balanced_accuracy':balanced_accuracy_score(val_y,val_pred),'outer_macro_f1':f1_score(val_y,val_pred,average='macro'),'inner_best_metrics':best_eval,'train_runtime_seconds':train_seconds,'train_samples_per_second':len(train_idx)*MAX_EPOCHS/train_seconds,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'process_rss_bytes':psutil.Process().memory_info().rss,'epoch':trainer.state.epoch,'global_step':trainer.state.global_step,'class_order':CLASSES,'outer_ids_sha256':hashlib.sha256('|'.join(frame.id.iloc[outer_val]).encode()).hexdigest(),'outer_prompt_groups':int(pd.Series(groups[outer_val]).nunique()),'external_data':False,'training_data_sha256':EXPECTED_SHA,'max_length':MAX_LEN}\n"
            "pd.DataFrame({'id':frame.id.iloc[outer_val].to_numpy(),'prompt_id':groups[outer_val],'label':frame.model.iloc[outer_val].to_numpy(),'prediction':[CLASSES[i] for i in val_pred]}).to_csv(OUT/'outer_fold_predictions.csv',index=False)\n"
            "np.savez_compressed(OUT/'outer_fold_probabilities.npz',ids=frame.id.iloc[outer_val].to_numpy(dtype=str),prompt_ids=groups[outer_val].astype(str),labels=val_y,class_order=np.asarray(CLASSES),probabilities=probs)\n"
            "trainer.save_model(str(OUT/'best_adapter')); tokenizer.save_pretrained(OUT/'best_adapter')\n"
            "(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2,default=float))\n"
            "print(json.dumps(metrics,indent=2,default=float))"
        ),
    ]
    nbformat.validate(notebook)
    nbformat.write(notebook, OUT / "v12_qlora_pilot.ipynb")
    metadata = {
        "id": "fad1928/llmprint-v12-qlora-pilot",
        "title": "LLMPrint V12 QLoRA Pilot",
        "code_file": "v12_qlora_pilot.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": ["fad1928/bitsandbytes-0510-cuda13"],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": [],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"],
    }
    (OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    build()
