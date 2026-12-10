"""Measure whether the approved Claude training sources are distinguishable."""

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from v5_baseline import OUTPUT
from v31a_claude_specialist import CLAUDE

from llmprint.training.v2 import load_data


def run():
    official, _ = load_data()
    official = official[official.model.isin(CLAUDE)].assign(
        source=0, group=lambda frame: "official:" + frame.prompt_id
    )
    previous = pd.read_parquet("artifacts/v3_1a/claude_screened.parquet")
    sampled = pd.concat(
        [
            previous[previous.model.eq(label)].sample(
                n=int(official.model.eq(label).sum()), random_state=571
            )
            for label in CLAUDE
        ]
    ).assign(source=1, group=lambda frame: "external:" + frame.ancestry.astype(str))
    joined = pd.concat([official, sampled], ignore_index=True)
    labels = joined.source.to_numpy()
    targets = joined.source.astype(str) + joined.model
    probabilities = {}
    folds = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=571).split(
            joined, targets, joined.group
        )
    )
    for name, texts in {
        "raw": joined.text,
        "punctuation_only": joined.text.map(lambda x: re.sub(r"[\w\s]", "", x)),
        "punctuation_removed": joined.text.map(lambda x: re.sub(r"[^\w\s]", "", x)),
    }.items():
        p = np.empty(len(labels))
        for train, valid in folds:
            if set(joined.group.iloc[train]) & set(joined.group.iloc[valid]):
                raise ValueError("Source probe ancestry leakage")
            model = make_pipeline(
                TfidfVectorizer(
                    analyzer="char", ngram_range=(2, 4), min_df=2, max_features=35_000
                ),
                LogisticRegression(C=1.0),
            ).fit(texts.iloc[train], labels[train])
            p[valid] = model.predict_proba(texts.iloc[valid])[:, 1]
        probabilities[name] = p
    result = pd.DataFrame(
        [
            {
                "input": name,
                "rows": len(labels),
                "source_balanced_accuracy": balanced_accuracy_score(labels, p >= 0.5),
                "source_roc_auc": roc_auc_score(labels, p),
            }
            for name, p in probabilities.items()
        ]
    )
    result.to_csv(OUTPUT / "source_probe.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
