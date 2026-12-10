"""Compare fixed Claude adaptation controls on the locked five-class cohort."""

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits
from v4_checkpoint1 import interval
from v5_baseline import OUTPUT, digest
from v5_external_audit import ROOT
from v31a_claude_specialist import CLAUDE, SETTINGS, fit_specialist, select_pool

from llmprint.training.v2 import load_data


def run():
    cohort_path = ROOT / "claude_conditional_eval.parquet"
    pin = json.loads((OUTPUT / "external_source_manifest.json").read_text())[
        "frozen_sha256"
    ]
    if digest(cohort_path) != pin:
        raise ValueError("External holdout changed")
    cohort = pd.read_parquet(cohort_path)
    official, _ = load_data()
    official = official[official.model.isin(CLAUDE)]
    settings = json.loads(SETTINGS.read_text())
    source = select_pool(
        pd.read_parquet("artifacts/v3_1a/claude_screened.parquet"), settings
    )
    y = pd.Index(CLAUDE).get_indexer(cohort.model)
    results, transforms = [], []
    reference = None
    with threadpool_limits(limits=2):
        for name, train, pool, ratio in (
            ("official_only", official, source.iloc[:0], 0),
            ("external_only", source, official.iloc[:0], 0),
            ("pooled_equal_rows", official, source, len(source) / len(official)),
            ("source_balanced", official, source, 1.0),
            (
                "v4_specialist_recipe",
                official,
                source,
                settings["external_to_official_training_weight"],
            ),
        ):
            classifier = fit_specialist(
                train, pool, {**settings, "external_to_official_training_weight": ratio}
            )
            positions = pd.Index(classifier.classes_).get_indexer(CLAUDE)
            pred = classifier.predict_proba(cohort.text)[:, positions].argmax(1)
            if reference is None:
                reference = pred
            ci = interval(y, pred, reference, cohort.prompt_id.to_numpy(), 1000)
            results.append(
                {
                    "adaptation": name,
                    "official_train_rows": len(official)
                    if name != "external_only"
                    else 0,
                    "external_train_rows": len(source)
                    if name != "official_only"
                    else 0,
                    "conditional_ba": balanced_accuracy_score(y, pred),
                    "conditional_macro_f1": f1_score(y, pred, average="macro"),
                    "lower_delta_vs_official": ci[0],
                    "upper_delta_vs_official": ci[1],
                }
            )
            print(results[-1], flush=True)
            if name == "v4_specialist_recipe":
                versions = {
                    "original": cohort.text,
                    "whitespace": cohort.text.map(lambda s: " ".join(s.split())),
                    "punctuation_removed": cohort.text.map(
                        lambda s: re.sub(r"[^\w\s]", "", s)
                    ),
                    "numeric_masking": cohort.text.map(
                        lambda s: re.sub(r"[0-9]+", "0", s)
                    ),
                    "first_40_words": cohort.text.map(
                        lambda s: " ".join(s.split()[:40])
                    ),
                    "drop_first_sentence": cohort.text.map(
                        lambda s: re.sub(r"^.*?[.!?]\s+", "", s, count=1)
                    ),
                }
                for transform, values in versions.items():
                    transformed = classifier.predict_proba(values)[:, positions].argmax(
                        1
                    )
                    transforms.append(
                        {
                            "transform": transform,
                            "rows_changed": int(values.ne(cohort.text).sum()),
                            "label_change_rate": float(np.mean(transformed != pred)),
                            "conditional_ba": balanced_accuracy_score(y, transformed),
                        }
                    )
    pd.DataFrame(results).to_csv(OUTPUT / "adaptation_results.csv", index=False)
    pd.DataFrame(transforms).to_csv(OUTPUT / "content_sensitivity.csv", index=False)


if __name__ == "__main__":
    run()
