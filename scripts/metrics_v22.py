"""Score the deployment ablations using existing official OOF outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.deploy_v22 import VARIANTS, geometric
from llmprint.training.v2 import load_data

frame, folds = load_data()
out = Path("reports/v2_2")
out.mkdir(parents=True, exist_ok=True)
root = Path("artifacts/v2/oof_predictions")
classes = np.asarray(MODEL_LABELS)
paths = {"fused": next(root.glob("fused-*.csv"))}
paths.update(
    {name: root / f"{name}.csv" for name in ("lexical", "contrastive", "lusr")}
)
arrays = {name: read_oof(path, frame, folds)[0] for name, path in paths.items()}
rows = []
for variant, components in VARIANTS.items():
    if variant == "D":
        p = read_oof(root / "rerank_extended_geometric_strength3.csv", frame, folds)[0]
    else:
        p = geometric([arrays[name] for name in components])
    y = classes[p.argmax(axis=1)]
    rows.append(
        {
            "variant": variant,
            "balanced_accuracy": balanced_accuracy_score(frame.model, y),
            "macro_f1": f1_score(frame.model, y, average="macro"),
            "fold_sd": np.std(
                [
                    balanced_accuracy_score(frame.model[folds == i], y[folds == i])
                    for i in range(5)
                ]
            ),
            "components": ",".join(components),
            "reranking": variant == "D",
        }
    )
pd.DataFrame(rows).to_csv(out / "variant_metrics.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
