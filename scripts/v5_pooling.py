"""Probe which frozen LUSR pooling strategy carries exact attribution signal."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer
from v4_checkpoint1 import metrics
from v5_baseline import OUTPUT

from llmprint.constants import MODEL_LABELS
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data
from llmprint.v5.neural import AttributionModel


def run():
    torch.set_num_threads(2)
    frame, folds = load_data()
    directory = Path("artifacts/v2_2/neural_release/lusr")
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    network = (
        AttributionModel(directory, len(MODEL_LABELS), "head", 8, 3)
        .encoder.eval()
        .to("cuda")
    )
    x = {"last_mean": [], "middle_mean": [], "last_cls": []}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for start in range(0, len(frame), 8):
            rows = frame.text.iloc[start : start + 8].tolist()
            tok = tokenizer(
                rows, padding=True, truncation=True, max_length=256, return_tensors="pt"
            ).to("cuda")
            h = network(**tok, output_hidden_states=True)
            mask = tok.attention_mask.unsqueeze(-1)
            for name, states in (
                ("last_mean", h.last_hidden_state),
                ("middle_mean", h.hidden_states[6]),
            ):
                x[name].append(
                    ((states.float() * mask).sum(1) / mask.sum(1)).cpu().numpy()
                )
            x["last_cls"].append(h.last_hidden_state[:, 0].float().cpu().numpy())
    del network
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    scores = []
    with threadpool_limits(limits=2):
        for name, pieces in x.items():
            vectors = np.vstack(pieces)
            p = np.empty((len(y), len(MODEL_LABELS)))
            for fold in np.unique(folds):
                valid = folds == fold
                head = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.12, max_iter=1000)
                )
                head.fit(vectors[~valid], frame.model[~valid])
                p[valid] = aligned_probabilities(head, vectors[valid])
            scores.append({"pooling": name, **metrics(y, p)})
    table = pd.DataFrame(scores)
    table.to_csv(OUTPUT / "pooling_comparison.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
