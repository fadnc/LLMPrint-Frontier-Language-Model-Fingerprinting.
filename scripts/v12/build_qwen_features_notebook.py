"""Build the pinned, offline Kaggle notebook for V12 Qwen feature research."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIR = ROOT / "kaggle" / "v12_qwen_features"
CLASS_ORDER = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]


def build_notebook() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nb = nbformat.v4.new_notebook()
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3"
            },
            "language_info": {"name": "python", "version": "3.10.12"},
        }
    )
    cells = [
        nbformat.v4.new_markdown_cell(
            "# V12-A01: Qwen3-8B multi-depth and causal likelihood features\n\n"
            "Official training passages only. This notebook uses the pinned official "
            "Apache-2.0 Qwen3-8B-Base artifact, runs offline, writes resumable pooled "
            "features, and performs five-fold prompt-grouped probes. It does not access "
            "test labels or external generated text."
        ),
        nbformat.v4.new_code_cell(
            "import gc, hashlib, json, os, time, warnings\n"
            "from pathlib import Path\n"
            "import numpy as np, pandas as pd, psutil, torch\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "from sklearn.decomposition import PCA\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, confusion_matrix\n"
            "from sklearn.model_selection import StratifiedGroupKFold\n"
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            f"CLASS_ORDER = {CLASS_ORDER!r}\n"
            "TRAIN_PATH = Path('/kaggle/input/competitions/name-that-llm/train.csv')\n"
            "MODEL_PATH = Path('/kaggle/input/models/qwen-lm/qwen-3/transformers/8b-base/1')\n"
            "OUT = Path('/kaggle/working/v12_features'); OUT.mkdir(parents=True, exist_ok=True)\n"
            "SEED, MAX_LENGTH, BATCH_SIZE, LAYER_COUNT = 42, 512, 1, 8\n"
            "EXPECTED_TRAIN_SHA256 = '40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707'\n"
            "MODEL_REVISION = '49e3418fbbbca6ecbdf9608b4d22e5a407081db4'\n"
            "assert torch.cuda.is_available(), 'A Kaggle GPU is required for this run'\n"
            "assert TRAIN_PATH.is_file() and MODEL_PATH.is_dir(), 'Pinned inputs not mounted'\n"
            "print(torch.cuda.get_device_name(0), 'GPU count:', torch.cuda.device_count())\n"
            "print('Mounted model size (GiB):', round(sum(p.stat().st_size for p in MODEL_PATH.rglob('*') if p.is_file())/2**30, 2))"
        ),
        nbformat.v4.new_code_cell(
            "def sha256_file(path):\n"
            "    h=hashlib.sha256()\n"
            "    with open(path,'rb') as f:\n"
            "        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)\n"
            "    return h.hexdigest()\n"
            "train = pd.read_csv(TRAIN_PATH)\n"
            "print('columns:', train.columns.tolist(), 'rows:', len(train))\n"
            "assert len(train)==2699, f'Unexpected official row count: {len(train)}'\n"
            "assert {'id','text','model','prompt_id'}.issubset(train.columns)\n"
            "assert sha256_file(TRAIN_PATH)==EXPECTED_TRAIN_SHA256, 'Official training checksum mismatch'\n"
            "assert set(train.model)==set(CLASS_ORDER), 'Class taxonomy mismatch'\n"
            "assert train.id.is_unique and train.text.notna().all()\n"
            "assert train.prompt_id.notna().all()\n"
            "print('class counts:', train.model.value_counts().reindex(CLASS_ORDER).to_dict())"
        ),
        nbformat.v4.new_code_cell(
            "# Memory-mapped extraction targets. Four pooled vectors per selected depth.\n"
            "manifest_path=OUT/'feature_manifest.json'\n"
            "partial_path=OUT/'pooled.partial.npy'\n"
            "ll_path=OUT/'likelihood.partial.npy'\n"
            "meta_path=OUT/'row_metadata.parquet'\n"
            "revision={'model':MODEL_REVISION,'source':'qwen-lm/qwen-3/Transformers/8b-base/1','"
            "train_sha256':EXPECTED_TRAIN_SHA256,'max_length':MAX_LENGTH,'precision':'float16'}\n"
            "if manifest_path.exists():\n"
            "    manifest=json.loads(manifest_path.read_text())\n"
            "    assert manifest['revision']==revision and manifest['n_rows']==len(train), 'Cache does not match run config'\n"
            "else:\n"
            "    tok=AutoTokenizer.from_pretrained(MODEL_PATH,local_files_only=True,trust_remote_code=False)\n"
            "    if tok.pad_token_id is None: tok.pad_token=tok.eos_token\n"
            "    tok.padding_side='right'\n"
            "    model=AutoModelForCausalLM.from_pretrained(MODEL_PATH,local_files_only=True,trust_remote_code=False,"
            "torch_dtype=torch.float16,device_map='auto',attn_implementation='sdpa')\n"
            "    model.eval(); layers=model.model.layers; depth=len(layers); hidden=model.config.hidden_size\n"
            "    layer_ids=np.rint(np.linspace(1,depth,LAYER_COUNT)).astype(int).tolist()\n"
            "    assert len(set(layer_ids))==LAYER_COUNT\n"
            "    captured={}\n"
            "    def capture(k):\n"
            "        def hook(_module,_inputs,output): captured[k]=output[0] if isinstance(output,tuple) else output\n"
            "        return hook\n"
            "    handles=[layers[i-1].register_forward_hook(capture(i)) for i in layer_ids if i<depth]\n"
            "    handles.append(model.model.norm.register_forward_hook(capture(depth)))\n"
            "    progress_path=OUT/'extraction_progress.json'\n"
            "    if progress_path.exists():\n"
            "        progress=json.loads(progress_path.read_text()); assert progress['revision']==revision and progress['rows']==len(train), 'Resume checkpoint mismatch'; resume=int(progress['next_row'])\n"
            "    else: resume=0\n"
            "    mode='r+' if resume and partial_path.exists() and ll_path.exists() else 'w+'\n"
            "    pooled=np.lib.format.open_memmap(partial_path,mode=mode,dtype=np.float16,shape=(len(train),LAYER_COUNT,4,hidden))\n"
            "    like=np.lib.format.open_memmap(ll_path,mode=mode,dtype=np.float32,shape=(len(train),31))\n"
            "    start=time.perf_counter(); next_row=resume\n"
            "    for start_i in range(resume,len(train),BATCH_SIZE):\n"
            "        rows=train.iloc[start_i:start_i+BATCH_SIZE]\n"
            "        texts=rows.text.astype(str).tolist()\n"
            "        encoded=tok(texts,padding=True,truncation=True,max_length=MAX_LENGTH,return_tensors='pt',return_attention_mask=True)\n"
            "        lengths=encoded.attention_mask.sum(1).tolist()\n"
            "        trunc=[len(tok(t,add_special_tokens=True,truncation=False).input_ids)>MAX_LENGTH for t in texts]\n"
            "        device=next(model.parameters()).device\n"
            "        encoded={k:v.to(device) for k,v in encoded.items()}\n"
            "        captured.clear()\n"
            "        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16): out=model(**encoded,use_cache=False,output_hidden_states=False,return_dict=True)\n"
            "        for j,layer_id in enumerate(layer_ids):\n"
            "            h=captured[layer_id].float(); layer_mask=encoded['attention_mask'].to(h.device).bool()\n"
            "            pos=torch.arange(layer_mask.shape[1],device=h.device).expand_as(layer_mask); rank=layer_mask.long().cumsum(1)-1; lens=layer_mask.sum(1); quarter=((lens+3)//4).clamp(min=1)\n"
            "            w=layer_mask.unsqueeze(-1).float(); mean=(h*w).sum(1)/lens[:,None]\n"
            "            last_pos=pos.masked_fill(~layer_mask,-1).max(1).values\n"
            "            last=h[torch.arange(len(rows),device=h.device),last_pos]\n"
            "            bm=layer_mask & (rank<quarter[:,None]); em=layer_mask & (rank>=(lens-quarter)[:,None])\n"
            "            begin=(h*bm.unsqueeze(-1)).sum(1)/quarter[:,None]; end=(h*em.unsqueeze(-1)).sum(1)/quarter[:,None]\n"
            "            pooled[start_i:start_i+len(rows),j]=torch.stack([mean,last,begin,end],1).half().cpu().numpy()\n"
            "        # Shift once: logits at t score token t+1. Keep vocab reductions bounded.\n"
            "        scores=out.logits[:,:-1,:]; targets=encoded['input_ids'].to(out.logits.device)[:,1:]; valid=encoded['attention_mask'].to(out.logits.device).bool()[:,1:]\n"
            "        logz=torch.logsumexp(scores.float(),dim=-1); target=scores.gather(-1,targets.unsqueeze(-1)).squeeze(-1).float()\n"
            "        nll=logz-target; maxlog=torch.full_like(logz,-torch.inf); expected=torch.zeros_like(logz); rnk=torch.ones_like(logz)\n"
            "        for v0 in range(0,scores.shape[-1],8192):\n"
            "            chunk=scores[:,:,v0:v0+8192].float(); maxlog=torch.maximum(maxlog,chunk.max(-1).values)\n"
            "            prob=torch.exp(chunk-logz.unsqueeze(-1)); expected+=(prob*chunk).sum(-1)\n"
            "            rnk+=(chunk>target.unsqueeze(-1)).sum(-1); del chunk,prob\n"
            "        ent=(logz-expected).clamp_min(0); top=torch.exp(maxlog-logz)\n"
            "        for bi in range(len(rows)):\n"
            "            m=valid[bi]; a=nll[bi,m]; e=ent[bi,m]; r=rnk[bi,m]; tp=top[bi,m]; q=lambda x,p:torch.quantile(x,torch.tensor(p,device=x.device))\n"
            "            n=max(1,(len(a)+3)//4); hb=e>=q(e,.75); lb=e<=q(e,.25); byte_count=len(texts[bi].encode('utf-8'))\n"
            "            vals=[a.mean(),a.std(unbiased=False),a.min(),a.max(),*torch.quantile(a,torch.tensor([.05,.1,.25,.5,.75,.9,.95],device=a.device)),a[:n].mean(),a[-n:].mean(),a.sum()/max(byte_count,1),e.mean(),e.std(unbiased=False),*torch.quantile(e,torch.tensor([.1,.5,.9],device=e.device)),a[hb].mean(),a[lb].mean(),r.log().mean(),torch.quantile(r.log(),torch.tensor(.5,device=r.device)),tp.mean(),(r<=1).float().mean(),(r<=5).float().mean(),(r<=10).float().mean(),(r<=100).float().mean(),torch.tensor(float(m.sum()),device=a.device),torch.tensor(float(byte_count),device=a.device),torch.tensor(float(trunc[bi]),device=a.device)]\n"
            "            like[start_i+bi]=torch.stack(vals).float().cpu().numpy()\n"
            "        next_row=start_i+len(rows)\n"
            "        progress_path.write_text(json.dumps({'next_row':next_row,'rows':len(train),'revision':revision}))\n"
            "        if next_row%100==0 or next_row==len(train):\n"
            "            pooled.flush(); like.flush(); print(next_row,'/',len(train),'sec',round(time.perf_counter()-start,1),'VRAM_GiB',round(torch.cuda.max_memory_allocated()/2**30,2),'RAM_GiB',round(psutil.Process().memory_info().rss/2**30,2))\n"
            "    for h in handles: h.remove()\n"
            "    meta_rows=[]\n"
            "    for i in range(0,len(train),64):\n"
            "        ts=train.text.iloc[i:i+64].astype(str).tolist(); batch=tok(ts,padding=False,truncation=False,add_special_tokens=True)['input_ids']\n"
            "        meta_rows.extend({'id':train.id.iloc[i+j],'prompt_id':train.prompt_id.iloc[i+j],'text_sha256':hashlib.sha256(t.encode()).hexdigest(),'token_count':len(batch[j]),'was_truncated':len(batch[j])>MAX_LENGTH} for j,t in enumerate(ts))\n"
            "    pd.DataFrame(meta_rows).to_parquet(meta_path,index=False)\n"
            "    manifest={'revision':revision,'n_rows':len(train),'hidden_size':hidden,'num_hidden_layers':depth,'layer_ids':layer_ids,'pooling':['mean','last_nonpadding','first_quarter_mean','last_quarter_mean'],'pooled_shape':[len(train),LAYER_COUNT,4,hidden],'likelihood_shape':[len(train),31],'likelihood_feature_names':['mean_nll','std_nll','min_nll','max_nll','nll_q05','nll_q10','nll_q25','nll_q50','nll_q75','nll_q90','nll_q95','first_quarter_mean_nll','last_quarter_mean_nll','mean_nll_per_utf8_byte','mean_entropy','std_entropy','entropy_q10','entropy_q50','entropy_q90','high_entropy_quartile_mean_nll','low_entropy_quartile_mean_nll','mean_log_observed_token_rank','median_log_observed_token_rank','top1_probability_mean','observed_rank_top1_rate','observed_rank_top5_rate','observed_rank_top10_rate','observed_rank_top100_rate','scored_token_count','utf8_byte_count','was_truncated'],'elapsed_seconds':time.perf_counter()-start,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),'peak_process_rss_bytes':psutil.Process().memory_info().rss}\n"
            "    manifest_path.write_text(json.dumps(manifest,indent=2))\n"
            "    del model, tok, pooled, like; gc.collect(); torch.cuda.empty_cache(); print(manifest)"
        ),
        nbformat.v4.new_code_cell(
            "# Fold-local probes: every scaler/PCA/classifier is fitted within its training fold.\n"
            "from sklearn.metrics import recall_score\n"
            "pooled=np.load(partial_path,mmap_mode='r'); likelihood=np.load(ll_path,mmap_mode='r')\n"
            "y=pd.Categorical(train.model,categories=CLASS_ORDER).codes; groups=train.prompt_id.to_numpy(); ids=train.id.to_numpy()\n"
            "assert (y>=0).all() and len(np.unique(groups))==150\n"
            "cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED); folds=list(cv.split(np.zeros(len(y)),y,groups))\n"
            "for tr,va in folds: assert not set(groups[tr]) & set(groups[va]); assert set(y[tr])==set(range(18)) and set(y[va])==set(range(18))\n"
            "def fit_oof(name, getx, pca_dim=None):\n"
            "    probs=np.zeros((len(y),18),np.float32)\n"
            "    for fold,(tr,va) in enumerate(folds):\n"
            "        xtr=np.asarray(getx(tr),np.float32); xva=np.asarray(getx(va),np.float32)\n"
            "        steps=[StandardScaler()]\n"
            "        if pca_dim: steps.append(PCA(n_components=min(pca_dim,len(tr)-1,xtr.shape[1]),svd_solver='randomized',random_state=SEED))\n"
            "        pipe=make_pipeline(*steps,LogisticRegression(C=.1,max_iter=1000,class_weight='balanced',solver='lbfgs'))\n"
            "        pipe.fit(xtr,y[tr]); raw=pipe.predict_proba(xva); probs[np.ix_(va,pipe[-1].classes_.astype(int))]=raw\n"
            "        print(name,'fold',fold,'BA',round(balanced_accuracy_score(y[va],probs[va].argmax(1)),4))\n"
            "    np.save(OUT/f'{name}_oof.npy',probs); return probs\n"
            "results=[]; layer_probs=[]\n"
            "for li in range(LAYER_COUNT):\n"
            "    p=fit_oof(f'layer{li+1:02d}_mean',lambda ix:pooled[ix,li,0,:]); layer_probs.append(p)\n"
            "    results.append((f'layer{li+1:02d}_mean',balanced_accuracy_score(y,p.argmax(1)),f1_score(y,p.argmax(1),average='macro')))\n"
            "for pool_idx,name in [(1,'final_last'),(0,'final_mean')]:\n"
            "    p=fit_oof(name,lambda ix:pooled[ix,-1,pool_idx,:]); results.append((name,balanced_accuracy_score(y,p.argmax(1)),f1_score(y,p.argmax(1),average='macro')))\n"
            "# Fold-local PCA on the eight-depth mean concatenation.\n"
            "p=fit_oof('multidepth_mean_pca',lambda ix:pooled[ix,:,0,:].reshape(len(ix),-1),pca_dim=256); results.append(('multidepth_mean_pca',balanced_accuracy_score(y,p.argmax(1)),f1_score(y,p.argmax(1),average='macro')))\n"
            "p=fit_oof('likelihood_only',lambda ix:likelihood[ix,:28]); results.append(('likelihood_only',balanced_accuracy_score(y,p.argmax(1)),f1_score(y,p.argmax(1),average='macro')))\n"
            "p=np.mean(layer_probs,axis=0); np.save(OUT/'mean_layer_probability_ensemble_oof.npy',p); results.append(('mean_layer_probability_ensemble',balanced_accuracy_score(y,p.argmax(1)),f1_score(y,p.argmax(1),average='macro')))\n"
            "metrics=[]\n"
            "for name,p in [('layer_ensemble',np.mean(layer_probs,axis=0)),('multidepth_mean_pca',np.load(OUT/'multidepth_mean_pca_oof.npy')),('likelihood_only',np.load(OUT/'likelihood_only_oof.npy')),('final_mean',np.load(OUT/'final_mean_oof.npy'))]:\n"
            "    pred=p.argmax(1); onehot=np.eye(18,dtype=np.float32)[y]; conf=np.max(p,axis=1); correct=(pred==y)\n"
            "    ece=sum(np.mean((conf>=lo)&(conf<hi))*abs(np.mean(correct[(conf>=lo)&(conf<hi)])-np.mean(conf[(conf>=lo)&(conf<hi)])) for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]) if np.any((conf>=lo)&(conf<hi)))\n"
            "    metrics.append({'experiment':name,'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'log_loss':log_loss(y,p,labels=np.arange(18)),'brier':np.mean(np.sum((p-onehot)**2,axis=1)),'ece_15bin':ece,'top2_accuracy':np.mean(np.any(np.argsort(p,axis=1)[:,-2:]==y[:,None],axis=1)),'top3_accuracy':np.mean(np.any(np.argsort(p,axis=1)[:,-3:]==y[:,None],axis=1))})\n"
            "    pd.DataFrame({'class':CLASS_ORDER,'recall':recall_score(y,pred,labels=np.arange(18),average=None,zero_division=0)}).to_csv(OUT/f'{name}_class_recall.csv',index=False)\n"
            "    pd.DataFrame(confusion_matrix(y,pred,labels=np.arange(18)),index=CLASS_ORDER,columns=CLASS_ORDER).to_csv(OUT/f'{name}_confusion.csv')\n"
            "pd.DataFrame(metrics).to_csv(OUT/'probe_metrics.csv',index=False)\n"
            "pd.DataFrame(results,columns=['experiment','balanced_accuracy','macro_f1']).to_csv(OUT/'probe_results.csv',index=False)\n"
            "np.savez_compressed(OUT/'oof_alignment.npz',ids=ids,prompt_ids=groups,class_order=np.array(CLASS_ORDER),labels=y,fold_id=np.array([next(i for i,(_,v) in enumerate(folds) if row in v) for row in range(len(y))]))\n"
            "print(pd.DataFrame(results,columns=['experiment','balanced_accuracy','macro_f1']).sort_values('balanced_accuracy',ascending=False))"
        ),
        nbformat.v4.new_code_cell(
            "# Persist checksums and confirm all numerical outputs are finite.\n"
            "for path in [partial_path,ll_path,meta_path,OUT/'probe_results.csv']:\n"
            "    assert path.exists(), path\n"
            "print('Outputs:',[(p.name,p.stat().st_size,sha256_file(p) if p.is_file() else None) for p in OUT.iterdir()])\n"
            "assert np.isfinite(np.load(ll_path,mmap_mode='r')).all()\n"
            "print('V12-A01 complete; no hidden test labels were loaded.')"
        ),
    ]
    nb.cells = cells
    nbformat.validate(nb)
    nbformat.write(nb, NOTEBOOK_DIR / "v12_qwen_features.ipynb")
    metadata = {
        "id": "fad1928/llmprint-v12-qwen-features",
        "title": "LLMPrint V12 Qwen Features",
        "code_file": "v12_qwen_features.ipynb",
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
    (NOTEBOOK_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    build_notebook()
