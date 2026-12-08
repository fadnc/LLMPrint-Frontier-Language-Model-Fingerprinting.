"""Prompt-disjoint, low-VRAM last-layer LUSR fine-tuning pilot."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from llmprint.constants import MODEL_LABELS
from llmprint.features.lusr import REVISION
from llmprint.training.v2 import REPORTS, ROOT, load_data


def pilot(checkpoint: Path, epochs: int = 5, outer: int = 0) -> dict:
    """Verify minibatch overfitting, then choose epochs with inner held-out prompts."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding, set_seed

    frame, folds = load_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this local pilot profile")
    torch.set_num_threads(2)
    set_seed(42 + outer)
    train, test = frame.loc[folds != outer], frame.loc[folds == outer]
    split = StratifiedGroupKFold(5, shuffle=True, random_state=43 + outer)
    fit, inner = next(split.split(train, train.model, train.prompt_id))
    development, validation = train.iloc[fit], train.iloc[inner]
    for a, b in ((development, validation), (development, test), (validation, test)):
        if set(a.prompt_id) & set(b.prompt_id):
            raise ValueError("Transformer pilot prompt leakage")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def loader(data, shuffle=False):
        data = data.reset_index(drop=True)
        tokens = tokenizer(data.text.tolist(), truncation=True, max_length=256)
        examples = [
            {
                **{key: value[i] for key, value in tokens.items()},
                "labels": MODEL_LABELS.index(data.model.iat[i]),
            }
            for i in range(len(data))
        ]
        return DataLoader(examples, batch_size=8, shuffle=shuffle, collate_fn=collator)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True)
            self.encoder.requires_grad_(False)
            self.encoder.encoder.layer[-2:].requires_grad_(True)
            self.head = nn.Sequential(
                nn.LayerNorm(768), nn.Dropout(0.1), nn.Linear(768, 18)
            )

        def forward(self, fields):
            hidden = self.encoder(**fields).last_hidden_state.float()
            mask = fields["attention_mask"].unsqueeze(-1)
            return self.head((hidden * mask).sum(1) / mask.sum(1))

    def optimizer_for(model):
        return torch.optim.AdamW(
            [
                {"params": model.head.parameters(), "lr": 0.0005},
                {
                    "params": model.encoder.encoder.layer[-2:].parameters(),
                    "lr": 0.000025,
                },
            ],
            weight_decay=0.02,
        )

    def step(model, batch):
        label = batch["labels"].to("cuda")
        fields = {k: v.to("cuda") for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(fields)
            loss = nn.functional.cross_entropy(logits, label)
        return loss, logits, label

    @torch.inference_mode()
    def scores(model, batches):
        model.eval()
        result, labels = [], []
        for batch in batches:
            _, logits, y = step(model, batch)
            result.extend(logits.float().softmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
        return np.asarray(result), np.asarray(labels)

    model = Network().to("cuda")
    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
        if dict(model.named_parameters()).get(name) is not None
        and dict(model.named_parameters())[name].requires_grad
    }
    debug_batch = next(iter(loader(development.sample(n=36, random_state=42))))
    optimizer = optimizer_for(model)
    scaler = torch.amp.GradScaler("cuda")
    debug_losses = []
    for _ in range(35):
        model.train()
        optimizer.zero_grad()
        loss, _, _ = step(model, debug_batch)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        debug_losses.append(loss.item())
    if debug_losses[-1] > 0.5 * debug_losses[0]:
        raise RuntimeError("Fine-tuning failed the minibatch learnability check")
    model.load_state_dict(initial_state, strict=False)
    optimizer = optimizer_for(model)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    best, stale, history = -1.0, 0, []
    train_batches, valid_batches = loader(development, True), loader(validation)
    directory = ROOT / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"lusr_tuned_outer{outer}.pt"
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        losses = []
        for i, batch in enumerate(train_batches):
            loss, _, _ = step(model, batch)
            accumulation = (
                1 if len(train_batches) % 2 and i + 1 == len(train_batches) else 2
            )
            scaler.scale(loss / accumulation).backward()
            losses.append(loss.item())
            if (i + 1) % 2 == 0 or i + 1 == len(train_batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        probability, y = scores(model, valid_batches)
        score = balanced_accuracy_score(y, probability.argmax(1))
        history.append(
            {"epoch": epoch + 1, "loss": float(np.mean(losses)), "inner_ba": score}
        )
        print(history[-1], flush=True)
        if score > best:
            best, stale = score, 0
            torch.save(
                {
                    k: v.detach().cpu()
                    for k, v in model.state_dict().items()
                    if k in initial_state
                },
                path,
            )
        else:
            stale += 1
            if stale == 2:
                break
    model.load_state_dict(torch.load(path, weights_only=True), strict=False)
    probability, y = scores(model, loader(test))
    result = {
        "outer_fold": outer,
        "revision": REVISION,
        "debug_loss_initial": debug_losses[0],
        "debug_loss_final": debug_losses[-1],
        "train_rows": len(development),
        "inner_rows": len(validation),
        "outer_rows": len(test),
        "history": history,
        "outer_ba": balanced_accuracy_score(y, probability.argmax(1)),
        "outer_macro_f1": f1_score(y, probability.argmax(1), average="macro"),
        "seconds": perf_counter() - start,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"transformer_pilot_outer{outer}.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    output = ROOT / "oof_predictions"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(probability, columns=MODEL_LABELS).assign(
        id=test.id.to_numpy()
    ).to_csv(
        output / f"lusr_tuned_pilot_outer{outer}.csv",
        index=False,
    )
    return result
