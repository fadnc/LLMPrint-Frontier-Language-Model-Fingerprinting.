"""Evaluate fold-local linear and MLP probes on pinned frozen embeddings."""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer
from v4_checkpoint1 import interval, metrics
from v5_baseline import ARTIFACT, OUTPUT

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.smoke import aligned_probabilities
from llmprint.training.v2 import load_data
from llmprint.v5.neural import AttributionModel


def run():
    frame, folds = load_data()
    checkpoint = ARTIFACT.parent / "checkpoints/distilroberta"
    tok = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    model = (
        AttributionModel(checkpoint, len(MODEL_LABELS), "head", 8, 3).eval().to("cuda")
    )
    vectors = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for offset in range(0, len(frame), 8):
            excerpt = frame.text.iloc[offset : offset + 8].tolist()
            inputs = tok(
                excerpt,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt",
            ).to("cuda")
            vectors.append(model.embed(inputs).float().cpu().numpy())
    del model
    features = {"distilroberta": np.vstack(vectors)}
    for name, source in (
        ("lusr", "artifacts/v2/embeddings/official_lusr.npz"),
        ("luar", "artifacts/v4/embeddings/luar.npz"),
    ):
        with np.load(source) as stored:
            np.testing.assert_array_equal(stored["ids"], frame.id)
            features[name] = stored["vectors"]
    cache = ARTIFACT.parent / "embeddings"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(
        cache / "distilroberta.npz",
        ids=frame.id.to_numpy(dtype=str),
        vectors=features["distilroberta"],
    )
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    v4, _ = read_oof(ARTIFACT / "champion_v4_oof.csv", frame, folds)
    result = []
    with threadpool_limits(limits=2):
        for name, vectors in features.items():
            for architecture in (
                ("linear", "mlp") if name == "distilroberta" else ("linear",)
            ):
                p = np.empty_like(v4)
                for fold in np.unique(folds):
                    valid = folds == fold
                    if architecture == "linear":
                        estimator = LogisticRegression(C=0.12, max_iter=1000)
                    else:
                        estimator = MLPClassifier(
                            hidden_layer_sizes=(64,),
                            alpha=1.0,
                            max_iter=100,
                            random_state=117,
                        )
                    model = make_pipeline(StandardScaler(), estimator).fit(
                        vectors[~valid], frame.model[~valid]
                    )
                    p[valid] = aligned_probabilities(model, vectors[valid])
                ci = interval(
                    y, p.argmax(1), v4.argmax(1), frame.prompt_id.to_numpy(), 1000
                )
                result.append(
                    {
                        "encoder": name,
                        "head": architecture,
                        **metrics(y, p),
                        "lower_delta_vs_V4": ci[0],
                        "upper_delta_vs_V4": ci[1],
                    }
                )
    report = pd.DataFrame(result)
    report.to_csv(OUTPUT / "encoder_comparison.csv", index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
