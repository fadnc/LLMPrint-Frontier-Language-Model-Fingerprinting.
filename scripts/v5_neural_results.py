"""Compare held-fold neural predictions and a fixed, small V4 probability blend."""

import json

import numpy as np
import pandas as pd
from v4_checkpoint1 import interval, metrics
from v5_baseline import ARTIFACT, OUTPUT, digest

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.training.v2 import load_data


def run():
    frame, folds = load_data()
    control, _ = read_oof(ARTIFACT / "champion_v4_oof.csv", frame, folds)
    y = pd.Index(MODEL_LABELS).get_indexer(frame.model)
    predictions = {}
    for filename in sorted(ARTIFACT.glob("*_0.csv")):
        if filename.name.startswith(("distilroberta_", "lusr_")):
            tag = filename.stem.rsplit("_", 1)[0]
            predictions[tag] = sorted(ARTIFACT.glob(f"{tag}_[0-4].csv"))
    results = []
    for name, paths in predictions.items():
        subset, probabilities = [], []
        for path in paths:
            fold = int(path.stem[-1])
            match = np.flatnonzero(folds == fold)
            table = pd.read_csv(path, dtype={"id": str})
            np.testing.assert_array_equal(frame.id.iloc[match], table.id)
            value = table[list(MODEL_LABELS)].to_numpy()
            np.testing.assert_allclose(value.sum(1), 1, atol=1e-6)
            subset.extend(match.tolist())
            probabilities.append(value)
        ix = np.asarray(subset)
        variants = {
            "same_rows_V4": control[ix],
            "neural": np.vstack(probabilities),
        }
        variants["V4_plus_fixed_20pct_neural"] = weighted_geometric(
            control[ix], variants["neural"], 0.20
        )
        for candidate, p in variants.items():
            low, high = interval(
                y[ix],
                p.argmax(1),
                control[ix].argmax(1),
                frame.prompt_id.iloc[ix].to_numpy(),
                1000,
            )
            results.append(
                {
                    "encoder_run": name,
                    "candidate": candidate,
                    "folds": len(paths),
                    "rows": len(ix),
                    **metrics(y[ix], p),
                    "lower_delta_vs_V4": low,
                    "upper_delta_vs_V4": high,
                }
            )
    table = pd.DataFrame(results)
    table.to_csv(OUTPUT / "neural_ablation_results.csv", index=False)
    manifest = {
        "checkpoints": {
            path.name: {"sha256": digest(path), "bytes": path.stat().st_size}
            for path in (ARTIFACT.parent / "adapters").glob("*.pt")
        },
        "probabilities": {
            path.name: digest(path) for paths in predictions.values() for path in paths
        },
        "distilroberta_snapshot": {
            path.name: digest(path)
            for path in (ARTIFACT.parent / "checkpoints/distilroberta").iterdir()
            if path.is_file()
        },
    }
    (OUTPUT / "neural_artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(
        table[
            [
                "encoder_run",
                "candidate",
                "folds",
                "balanced_accuracy",
                "lower_delta_vs_V4",
                "upper_delta_vs_V4",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
