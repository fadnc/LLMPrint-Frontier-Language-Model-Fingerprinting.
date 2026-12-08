"""Measure official-vs-external shift on class-matched, group-disjoint rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from llmprint.features.v2 import StyleNeighborhood
from llmprint.models.classical.smoke import logistic

if __name__ == "__main__":
    root = Path("data/processed/v2")
    official = pd.read_parquet(root / "official.parquet")
    external = pd.read_parquet(root / "external_verified.parquet")
    rows = []
    for label in sorted(set(official.model) & set(external.model)):
        a, b = official[official.model.eq(label)], external[external.model.eq(label)]
        n = min(len(a), len(b))
        rows.extend([a.sample(n=n, random_state=42), b.sample(n=n, random_state=42)])
    matched = pd.concat(rows, ignore_index=True)
    groups = matched.source + "/" + matched.ancestry
    split = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    pred = np.empty(len(matched), dtype=object)
    scores = []
    for fold, (fit, test) in enumerate(split.split(matched, matched.source, groups)):
        assert not set(groups.iloc[fit]) & set(groups.iloc[test])
        model = make_pipeline(
            StyleNeighborhood(context=False), StandardScaler(), logistic(0.2)
        )
        model.fit(matched.text.iloc[fit], matched.source.iloc[fit])
        pred[test] = model.predict(matched.text.iloc[test])
        scores.append(
            {
                "fold": fold,
                "rows": len(test),
                "balanced_accuracy": balanced_accuracy_score(
                    matched.source.iloc[test], pred[test]
                ),
            }
        )
    scores.append(
        {
            "fold": "pooled",
            "rows": len(matched),
            "balanced_accuracy": balanced_accuracy_score(matched.source, pred),
        }
    )
    pd.DataFrame(scores).to_csv("reports/v2/source_domain_probe.csv", index=False)
    print(scores[-1])
