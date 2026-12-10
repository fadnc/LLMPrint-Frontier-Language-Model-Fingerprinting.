"""Compare frozen and adapted LUSR geometry on untouched outer prompts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
from transformers import AutoTokenizer
from v5_baseline import OUTPUT

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.training.v2 import load_data
from llmprint.v5.neural import AttributionModel


def run():
    torch.set_num_threads(2)
    frame, folds = load_data()
    held = folds == 0
    checkpoint = Path("artifacts/v2_2/neural_release/lusr")
    tok = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    labels = frame.model.to_numpy()
    prompts = frame.prompt_id.to_numpy()
    providers = frame.model.map(MODEL_TO_PROVIDER).to_numpy()
    topics = frame.prompt_id.map(
        pd.read_csv(OUTPUT / "topic_partition_571.csv").set_index("prompt_id").topic
    ).to_numpy()
    held_labels, held_prompts = labels[held], prompts[held]
    same = held_labels[:, None] == held_labels[None, :]
    common = held_prompts[:, None] == held_prompts[None, :]
    siblings = providers[held, None] == providers[held][None, :]
    rows = []
    for objective in ("frozen", "paired", "contrastive"):
        network = AttributionModel(
            checkpoint,
            len(MODEL_LABELS),
            "head" if objective == "frozen" else "lora",
            8,
            3,
        )
        if objective != "frozen":
            checkpoint_file = (
                Path("artifacts/v5/adapters") / f"lusr_{objective}_lora_0.pt"
            )
            missing, unexpected = network.load_state_dict(
                torch.load(checkpoint_file, weights_only=True), strict=False
            )
            if unexpected or any(
                name.endswith(("down.weight", "up.weight")) for name in missing
            ):
                raise ValueError("Adapter checkpoint does not match architecture")
        network.eval().to("cuda")
        vectors = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(frame), 8):
                batch = tok(
                    frame.text.iloc[start : start + 8].tolist(),
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to("cuda")
                vectors.append(network.embed(batch).float().cpu().numpy())
        del network
        x = normalize(np.vstack(vectors))
        h = x[held]
        distance = 1 - h @ h.T
        seen_classes = ~np.isin(held_labels, MODEL_LABELS[::4])
        prompt_head = LogisticRegression(C=1, max_iter=1000).fit(
            h[seen_classes], held_prompts[seen_classes]
        )
        topic_head = LogisticRegression(C=1, max_iter=1000).fit(x[~held], topics[~held])
        rows.append(
            {
                "representation": objective,
                "held_rows": len(h),
                "same_model_across_prompt_distance": distance[same & ~common].mean(),
                "same_provider_other_model_same_prompt_distance": distance[
                    siblings & ~same & common
                ].mean(),
                "different_model_across_prompt_distance": distance[
                    ~same & ~common
                ].mean(),
                "held_author_prompt_probe_BA": balanced_accuracy_score(
                    held_prompts[~seen_classes], prompt_head.predict(h[~seen_classes])
                ),
                "held_prompt_topic_probe_BA": balanced_accuracy_score(
                    topics[held], topic_head.predict(h)
                ),
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT / "representation_geometry.csv", index=False)


if __name__ == "__main__":
    run()
