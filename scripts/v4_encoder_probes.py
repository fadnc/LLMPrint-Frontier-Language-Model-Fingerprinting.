"""Measure independent LUAR and DistilGPT2 feature additions offline."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data
from llmprint.v4.replay import sha256

ROOT = Path("artifacts/v4")
REPORT = Path("reports/v4")
REVISIONS = {
    "luar": "f1db50251805ed69b43cf4f72ea2f0e231f36a1c",
    "distilgpt2": "2290a62682d06624634c1f46a6ad5be0f47f38aa",
}


def likelihood(logits, ids, mask):
    """Summarize shifted token losses, ranks and local distribution entropy."""
    import torch

    entries = []
    for row, tokens, valid in zip(logits[:, :-1], ids[:, 1:], mask[:, 1:], strict=True):
        chunks = []
        for scores, target in zip(
            row[valid.bool()].split(32), tokens[valid.bool()].split(32), strict=True
        ):
            scores = scores.float()
            chosen = scores.gather(1, target[:, None]).squeeze(1)
            log_total = torch.logsumexp(scores, dim=1)
            rank = (scores > chosen[:, None]).sum(1) + 1
            entropy = log_total - (scores.softmax(1) * scores).sum(1)
            chunks.append(
                torch.stack((log_total - chosen, rank.float().log(), entropy), dim=1)
            )
        if not chunks:
            entries.append(np.zeros(21))
            continue
        values = torch.cat(chunks).cpu().numpy()
        mid = max(1, len(values) // 2)
        entries.append(
            np.concatenate(
                (
                    values.mean(0),
                    values.std(0),
                    np.quantile(values, [0.1, 0.5, 0.9], axis=0).ravel(),
                    values[:mid].mean(0),
                    values[-mid:].mean(0),
                )
            )
        )
    return np.vstack(entries)


def extract(name, frame):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("The reference feature run requires the available local GPU")
    cache = ROOT / "embeddings" / f"{name}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    path = (ROOT / "encoders" / name).resolve()
    recipe = json.dumps(
        {
            "revision": REVISIONS[name],
            "weights": sha256(path / "model.safetensors"),
            "train": sha256(Path("data/raw/train.csv")),
            "max_tokens": 256,
            "dtype": "float16",
            "source": {
                f: sha256(path / f)
                for f in ("config.py", "model.py")
                if (path / f).is_file()
            },
        },
        sort_keys=True,
    )
    if cache.is_file():
        with np.load(cache) as saved:
            if saved["recipe"].item() == recipe and np.array_equal(
                saved["ids"], frame.id
            ):
                return saved["vectors"], recipe, 0, 0
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    before = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if name == "luar":
        # The pinned config.py and model.py were reviewed. All model files are local.
        model = AutoModel.from_pretrained(
            path, local_files_only=True, trust_remote_code=True, dtype=torch.float16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float16
        )
    model = model.eval().to("cuda")
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(frame), 8):
            encoded = tokenizer(
                frame.text.iloc[start : start + 8].tolist(),
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to("cuda")
            if name == "luar":
                result = (
                    model(
                        input_ids=encoded.input_ids[:, None, :],
                        attention_mask=encoded.attention_mask[:, None, :],
                    )
                    .float()
                    .cpu()
                    .numpy()
                )
            else:
                out = model(**encoded, use_cache=False)
                result = likelihood(
                    out.logits, encoded.input_ids, encoded.attention_mask
                )
            vectors.append(result)
            if start % 512 == 0:
                print(f"{name}: {start}/{len(frame)}", flush=True)
    output = np.vstack(vectors)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite features")
    np.savez_compressed(
        cache, vectors=output, ids=frame.id.to_numpy(dtype=str), recipe=recipe
    )
    peak = torch.cuda.max_memory_allocated()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return output, recipe, perf_counter() - before, peak


def run(name):
    frame, folds = load_data()
    x, recipe, seconds, vram = extract(name, frame)
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    baseline = read_oof(ROOT / "predictions/champion_b_oof.csv", frame, folds)[0]
    p = np.empty_like(baseline)
    with threadpool_limits(limits=2):
        for fold in range(5):
            valid = folds == fold
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
            )
            model.fit(x[~valid], frame.model[~valid])
            p[valid] = aligned_probabilities(model, x[valid])
    rows = []
    for label, probs in (
        (name, p),
        (f"B_plus_{name}", weighted_geometric(baseline, p, 0.20)),
    ):
        ci = interval(
            y, probs.argmax(1), baseline.argmax(1), frame.prompt_id.to_numpy(), 1000
        )
        rows.append(
            {
                "candidate": label,
                **metrics(y, probs),
                "paired_delta_lower_95": ci[0],
                "paired_delta_upper_95": ci[1],
                "feature_runtime_seconds": seconds,
                "peak_allocated_vram_bytes": vram,
                "recipe": recipe,
            }
        )
        out = pd.DataFrame(probs, columns=MODEL_LABELS)
        out.insert(0, "prediction", np.asarray(MODEL_LABELS)[probs.argmax(1)])
        out.insert(0, "fold", folds)
        out.insert(0, "id", frame.id)
        out.to_csv(ROOT / f"predictions/{label}.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / f"{name}_evaluation.csv", index=False)
    print(result.drop(columns="recipe").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=list(REVISIONS))
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    run(args.encoder)
