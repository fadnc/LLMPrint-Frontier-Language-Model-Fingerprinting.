"""Run fixed small CPU tree ensembles on independent stylometric fingerprints."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.feature_extraction import DictVectorizer
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval, metrics
from xgboost import XGBClassifier

from llmprint.constants import MODEL_LABELS
from llmprint.evaluation.smoke import read_oof
from llmprint.inference.augment_v3 import weighted_geometric
from llmprint.training.v2 import load_data
from llmprint.v4.fingerprints import fingerprints


def main():
    report, artifacts = Path("reports/v4"), Path("artifacts/v4/predictions")
    frame, folds = load_data()
    labels = np.asarray(MODEL_LABELS)
    y = pd.Index(labels).get_indexer(frame.model)
    base = read_oof(artifacts / "champion_b_oof.csv", frame, folds)[0]
    families = [fingerprints(text) for text in frame.text]
    features = [
        {
            f"{family}:{key}": val
            for family in ("style", "statistics", "discourse")
            for key, val in row[family].items()
        }
        for row in families
    ]
    candidates = {
        "catboost": lambda: CatBoostClassifier(
            iterations=100,
            depth=4,
            verbose=False,
            thread_count=2,
            random_seed=42,
            allow_writing_files=False,
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=100, num_leaves=15, n_jobs=2, verbosity=-1, random_state=42
        ),
        "xgboost": lambda: XGBClassifier(
            n_estimators=100, max_depth=4, n_jobs=2, tree_method="hist", random_state=42
        ),
    }
    results = []
    with threadpool_limits(limits=2):
        for name, create in candidates.items():
            p = np.empty_like(base)
            start = perf_counter()
            for fold in range(5):
                valid = folds == fold
                vec = DictVectorizer(sparse=False)
                x = vec.fit_transform([features[i] for i in np.flatnonzero(~valid)])
                val = vec.transform([features[i] for i in np.flatnonzero(valid)])
                model = create()
                model.fit(x, y[~valid])
                order = pd.Index(model.classes_).get_indexer(np.arange(len(labels)))
                if (order < 0).any():
                    raise ValueError("Missing class in tree fit")
                p[valid] = model.predict_proba(val)[:, order]
            output = weighted_geometric(base, p, 0.20)
            for candidate, probabilities in ((name, p), (f"B_plus_{name}", output)):
                ci = interval(
                    y, probabilities.argmax(1), base.argmax(1), frame.prompt_id, 1000
                )
                results.append(
                    {
                        "candidate": candidate,
                        **metrics(y, probabilities),
                        "paired_delta_lower_95": ci[0],
                        "paired_delta_upper_95": ci[1],
                        "fit_predict_seconds": perf_counter() - start,
                    }
                )
                rows = pd.DataFrame(probabilities, columns=labels)
                rows.insert(0, "prediction", labels[probabilities.argmax(1)])
                rows.insert(0, "fold", folds)
                rows.insert(0, "id", frame.id)
                rows.to_csv(artifacts / f"{candidate}.csv", index=False)
            print(name, results[-1], flush=True)
    pd.DataFrame(results).to_csv(report / "tree_ablation_results.csv", index=False)


if __name__ == "__main__":
    main()
