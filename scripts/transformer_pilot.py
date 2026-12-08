"""Run a bounded, prompt-disjoint MiniLM transformer fine-tuning pilot."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import grouped_folds, read_passages
from llmprint.features.embeddings import MODEL_ID, REVISION, snapshot_path


def run(config_path: Path) -> None:
    """Train on pilot prompts, select epochs on inner prompts, and score one outer fold."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the configured pilot budget")
    set_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2)
    data = read_passages(Path(cfg["data_dir"]) / "train.csv", training=True)
    outer = grouped_folds(data, cfg["seed"]) == cfg["outer_fold"]
    development, test = data.loc[~outer], data.loc[outer]
    split = StratifiedGroupKFold(4, shuffle=True, random_state=cfg["seed"])
    fit, validation = next(
        split.split(development, development.model, development.prompt_id)
    )
    train, dev = development.iloc[fit], development.iloc[validation]
    candidates = sorted(train.prompt_id.unique())
    rng = np.random.default_rng(cfg["seed"])
    prompts = rng.choice(candidates, cfg["pilot_training_prompts"], replace=False)
    train = train.loc[train.prompt_id.isin(prompts)]
    for left, right in ((train, dev), (train, test), (dev, test)):
        if set(left.prompt_id) & set(right.prompt_id):
            raise ValueError("Pilot prompt leakage")
    label_order = list(MODEL_LABELS)
    checkpoint = snapshot_path()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    lengths = tokenizer(train.text.tolist(), truncation=False)["input_ids"]
    length_stats = np.quantile(
        [len(row) for row in lengths], [0.5, 0.9, 0.95, 1]
    ).tolist()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def loader(frame: pd.DataFrame, shuffle: bool = False) -> DataLoader:
        tokens = tokenizer(
            frame.text.tolist(), truncation=True, max_length=cfg["max_length"]
        )
        examples = [
            {**{k: v[i] for k, v in tokens.items()}, "labels": label_order.index(label)}
            for i, label in enumerate(frame.model)
        ]
        return DataLoader(
            examples, batch_size=cfg["batch_size"], shuffle=shuffle, collate_fn=collator
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        local_files_only=True,
        num_labels=len(label_order),
        id2label=dict(enumerate(label_order)),
        label2id={code: i for i, code in enumerate(label_order)},
        classifier_dropout=cfg["dropout"],
    ).to("cuda")
    train_batches, dev_batches, test_batches = (
        loader(train, True),
        loader(dev),
        loader(test),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    steps = math.ceil(len(train_batches) / cfg["accumulation_steps"]) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, max(1, int(0.1 * steps)), steps
    )
    scaler = torch.amp.GradScaler("cuda")
    output = Path("artifacts/checkpoints/smoke_transformer_pilot")
    output.mkdir(parents=True, exist_ok=True)
    best = -np.inf
    stale = 0
    history = []
    started = perf_counter()

    @torch.inference_mode()
    def evaluate(batches: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        probabilities, targets = [], []
        for batch in batches:
            targets.extend(batch.pop("labels").numpy())
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(
                    **{key: value.to("cuda") for key, value in batch.items()}
                ).logits
            probabilities.extend(logits.float().softmax(dim=1).cpu().numpy())
        return np.asarray(targets), np.asarray(probabilities)

    for epoch in range(cfg["epochs"]):
        model.train()
        optimizer.zero_grad()
        losses = []
        for i, batch in enumerate(train_batches):
            period = cfg["accumulation_steps"]
            size = min(period, len(train_batches) - (i // period) * period)
            batch = {key: value.to("cuda") for key, value in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                result = model(**batch)
                loss = result.loss / size
            scaler.scale(loss).backward()
            losses.append(float(result.loss.detach()))
            if (i + 1) % period == 0 or i + 1 == len(train_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad()
        y, p = evaluate(dev_batches)
        score = balanced_accuracy_score(y, p.argmax(axis=1))
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "inner_balanced_accuracy": score,
            }
        )
        print(history[-1], flush=True)
        if score > best:
            stale = 0
            best = score
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    model = AutoModelForSequenceClassification.from_pretrained(
        output, local_files_only=True
    ).to("cuda")
    y, p = evaluate(test_batches)
    pred = p.argmax(axis=1)
    metrics = {
        "pretrained": MODEL_ID,
        "revision": REVISION,
        "config": cfg,
        "history": history,
        "train_rows": len(train),
        "inner_validation_rows": len(dev),
        "outer_validation_rows": len(test),
        "token_length_quantiles": length_stats,
        "elapsed_seconds": perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "outer_balanced_accuracy": balanced_accuracy_score(y, pred),
        "outer_macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "outer_classification": classification_report(
            y,
            pred,
            labels=list(range(len(label_order))),
            target_names=label_order,
            output_dict=True,
            zero_division=0,
        ),
    }
    pd.DataFrame(p, columns=label_order).assign(id=test.id.to_numpy()).to_csv(
        "artifacts/oof_predictions/transformer_pilot_outer_fold.csv",
        index=False,
    )
    Path("reports/smoke_transformer_pilot.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(f"Outer pilot balanced accuracy {metrics['outer_balanced_accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/smoke_transformer_pilot.yaml"),
    )
    run(parser.parse_args().config)
