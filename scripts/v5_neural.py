"""Run a bounded, leakage-safe DistilRoBERTa pilot with one held-out fold."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.nn import functional as F
from transformers import AutoTokenizer
from v5_baseline import ARTIFACT, OUTPUT, digest

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS
from llmprint.data.official import grouped_folds
from llmprint.training.v2 import load_data
from llmprint.v5.neural import AttributionModel


def run(mode: str, fold: int, sanity: bool, backbone: str, objective: str) -> None:
    start = perf_counter()
    cfg = yaml.safe_load(Path("configs/v5/training.yaml").read_text())
    encoder = yaml.safe_load(Path("configs/v5/models.yaml").read_text())[backbone]
    checkpoint = Path(encoder["cache"])
    if (
        backbone == "distilroberta"
        and (checkpoint / "revision.txt").read_text().strip() != encoder["revision"]
    ):
        raise ValueError("Unexpected encoder revision")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for V5 pilot")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"] + fold)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    frame, folds = load_data()
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    provider_indices = pd.Index(PROVIDERS).get_indexer(
        [MODEL_TO_PROVIDER[name] for name in MODEL_LABELS]
    )
    outer = np.flatnonzero(folds == fold)
    remainder = np.flatnonzero(folds != fold)
    inner = grouped_folds(frame.iloc[remainder].reset_index(drop=True), cfg["seed"])
    train, dev = remainder[inner != 0], remainder[inner == 0]
    if sanity:
        train = np.array([train[y[train] == i][0] for i in range(len(MODEL_LABELS))])
        dev = train
    elif set(frame.prompt_id.iloc[outer]) & set(
        frame.prompt_id.iloc[np.r_[train, dev]]
    ):
        raise ValueError("Outer prompt leakage")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    tokens = tokenizer(
        frame.text.tolist(), truncation=True, max_length=cfg["max_tokens"]
    )
    examples = [
        {name: value[index] for name, value in tokens.items()}
        for index in range(len(y))
    ]
    model = AttributionModel(
        checkpoint, len(MODEL_LABELS), mode, cfg["lora_rank"], cfg["lora_last_layers"]
    ).to(device)
    provider_head = torch.nn.Linear(
        model.encoder.config.hidden_size, len(PROVIDERS)
    ).to(device)
    projection = torch.nn.Linear(model.encoder.config.hidden_size, 64).to(device)
    use_provider = objective in {"provider", "both"}
    use_contrastive = objective in {"contrastive", "both"}
    weights = [p for p in model.parameters() if p.requires_grad]
    if use_provider:
        weights.extend(provider_head.parameters())
    if use_contrastive:
        weights.extend(projection.parameters())
    optimizer = torch.optim.AdamW(
        weights,
        lr=0.003 if sanity else (0.00008 if mode == "unfreeze" else 0.001),
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    min_gpu_free, _ = torch.cuda.mem_get_info()
    if min_gpu_free < 750 * 2**20:
        raise RuntimeError("Less than 750 MiB available after loading the encoder")
    rng = np.random.default_rng(cfg["seed"] + fold)
    tag = f"{mode}_{'sanity' if sanity else fold}"
    if backbone != "distilroberta" or objective != "plain":
        tag = f"{backbone}_{objective}_{tag}"
    batch = cfg["physical_batch"]
    accumulation = cfg["accumulation"]
    paired = objective != "plain"
    training_groups = frame.iloc[train].groupby("prompt_id").indices
    group_rows = {
        str(group): train[indices] for group, indices in training_groups.items()
    }
    complete = [
        group
        for group, rows in group_rows.items()
        if len(np.unique(y[rows])) == len(MODEL_LABELS)
    ]
    families = [
        np.flatnonzero(provider_indices == g) for g in np.unique(provider_indices)
    ]
    all_classes = np.arange(len(MODEL_LABELS))
    if paired and (batch != 4 or len(complete) < 2 or sanity):
        raise ValueError(
            "Paired experiments require two complete training prompts and a batch of four"
        )

    def training_order():
        if not paired:
            return rng.permutation(train)
        ordered = []
        for _ in range(len(train) // 4):
            group_a, group_b = rng.choice(complete, size=2, replace=False)
            a = rng.integers(len(MODEL_LABELS))
            siblings = families[provider_indices[a]]
            alternatives = siblings if len(siblings) > 1 else all_classes
            b = rng.choice(alternatives[alternatives != a])
            for group in (group_a, group_b):
                rows = group_rows[group]
                ordered.extend((rows[y[rows] == a][0], rows[y[rows] == b][0]))
        return np.asarray(ordered)

    def inputs(indices):
        return tokenizer.pad(
            [examples[i] for i in indices],
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to(device)

    @torch.inference_mode()
    def evaluate(indices):
        model.eval()
        results = []
        for position in range(0, len(indices), batch * 2):
            x = inputs(indices[position : position + batch * 2])
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            results.append(logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(results)

    best, selected, history = -1.0, None, []
    for epoch in range(25 if sanity else cfg["epochs"]):
        model.train()
        if mode == "head":
            model.encoder.eval()
        shuffled = training_order()
        losses, norms = [], []
        skipped = 0
        for offset in range(0, len(shuffled), batch * accumulation):
            window = shuffled[offset : offset + batch * accumulation]
            optimizer.zero_grad(set_to_none=True)
            for position in range(0, len(window), batch):
                ix = window[position : position + batch]
                x = inputs(ix)
                gold = torch.as_tensor(y[ix], device=device)
                with torch.autocast("cuda", dtype=torch.float16):
                    embeddings = model.embed(x)
                    logits = model.head(embeddings)
                    loss = F.cross_entropy(logits, gold)
                    if use_provider:
                        provider_gold = torch.as_tensor(
                            provider_indices[y[ix]], device=device
                        )
                        loss = loss + 0.2 * F.cross_entropy(
                            provider_head(embeddings), provider_gold
                        )
                    if use_contrastive:
                        z = F.normalize(projection(embeddings).float(), dim=-1)
                        similarity = z @ z.T / 0.15
                        nonself = ~torch.eye(len(z), dtype=torch.bool, device=device)
                        positives = gold[:, None].eq(gold[None, :]) & nonself
                        log_denom = similarity.masked_fill(
                            ~nonself, -torch.inf
                        ).logsumexp(1)
                        positive_score = (similarity * positives).sum(
                            1
                        ) / positives.sum(1)
                        loss = loss + 0.10 * (log_denom - positive_score).mean()
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite training loss")
                scaler.scale(loss * len(ix) / len(window)).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(weights, 1.0)
            if bool(torch.isfinite(grad)):
                norms.append(float(grad))
            else:
                skipped += 1
            scaler.step(optimizer)
            scaler.update()
        p = evaluate(dev)
        ba = balanced_accuracy_score(y[dev], p.argmax(1))
        if ba > best:
            best = ba
            selected = {
                name: param.detach().cpu().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
        row = {
            "mode": mode,
            "backbone": backbone,
            "revision": encoder["revision"],
            "objective": objective,
            "fold": fold,
            "sanity": sanity,
            "seed": cfg["seed"] + fold,
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "dev_log_loss": float(
                -np.log(p[np.arange(len(dev)), y[dev]].clip(1e-12)).mean()
            ),
            "dev_balanced_accuracy": ba,
            "dev_macro_f1": f1_score(y[dev], p.argmax(1), average="macro"),
            "gradient_norm_mean": float(np.mean(norms)) if norms else None,
            "skipped_nonfinite_updates": skipped,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "rows": len(train),
            "wall_seconds": perf_counter() - start,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "rss_bytes": psutil.Process().memory_info().rss,
            "trainable_parameters": sum(p.numel() for p in weights),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(OUTPUT / f"training_{tag}.csv", index=False)
        print(json.dumps(row), flush=True)
        if sanity and ba >= 0.95:
            break
    if sanity:
        if best < 0.95:
            raise RuntimeError(f"Sanity fit did not reach 0.95: {best:.3f}")
        return
    model.load_state_dict(selected, strict=False)
    probs = evaluate(outer)
    pred = pd.DataFrame(probs, columns=MODEL_LABELS)
    pred.insert(0, "id", frame.id.iloc[outer].to_numpy())
    pred.to_csv(
        ARTIFACT
        / (
            f"{backbone}_{objective}_{mode}_{fold}.csv"
            if tag != f"{mode}_{fold}"
            else f"{backbone}_{mode}_{fold}.csv"
        ),
        index=False,
    )
    ckpt = Path("artifacts/v5/adapters") / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(selected, ckpt)
    print(
        json.dumps(
            {
                "outer_ba": balanced_accuracy_score(y[outer], probs.argmax(1)),
                "checkpoint_sha256": digest(ckpt),
                "checkpoint_bytes": ckpt.stat().st_size,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("head", "lora", "unfreeze"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument(
        "--backbone", choices=("distilroberta", "lusr"), default="distilroberta"
    )
    parser.add_argument(
        "--objective",
        choices=("plain", "paired", "provider", "contrastive", "both"),
        default="plain",
    )
    run(**vars(parser.parse_args()))
