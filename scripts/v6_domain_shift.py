"""Compare screened source style and frozen LUSR distributions."""

import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from llmprint.features.lusr import encode
from llmprint.v6.sources import REPORT, ROOT


def describe(frame):
    text = frame.text
    words = text.str.split().str.len()

    def per_100(token):
        return float((text.str.count(token) * 100 / words).mean())

    return {
        "rows": len(frame),
        "word_mean": float(words.mean()),
        "word_median": float(words.median()),
        "em_dash_per_100": per_100("\u2014"),
        "semicolons_per_100": per_100(";"),
        "curly_apostrophes_per_100": per_100("\u2019"),
        "sentences_estimate": float(text.str.count(r"[.!?](?:\s|$)").mean()),
        "multiline_fraction": float(text.str.contains("\n", regex=False).mean()),
        "list_prefix_fraction": float(
            text.str.contains(r"(?m)^\s*(?:[-*]|\d+\.)\s+").mean()
        ),
        "mean_type_token_ratio": float(
            text.map(
                lambda s: (
                    len(set(re.findall(r"\w+", s.casefold())))
                    / max(1, len(re.findall(r"\w+", s)))
                )
            ).mean()
        ),
    }


def run():
    start = perf_counter()
    official = pd.read_csv("data/raw/train.csv")
    admitted = pd.read_parquet(ROOT / "canonical/publisher_attested.parquet")
    evaluation = pd.read_parquet(ROOT / "canonical/independent_evaluation.parquet")
    rows = []
    vectorizer = HashingVectorizer(
        n_features=16384, ngram_range=(1, 2), stop_words="english"
    )
    topic_map = (
        pd.read_csv("reports/v4/topic_assignments.csv")
        .set_index("prompt_id")
        .topic_cluster
    )
    official_topics = official.prompt_id.map(topic_map).to_numpy()
    topic_count = len(topic_map.unique())
    features = vectorizer.transform(official.text)
    topics = normalize(
        np.vstack(
            [
                np.asarray(features[official_topics == i].mean(axis=0)).ravel()
                for i in range(topic_count)
            ]
        )
    )

    def vocabulary(texts):
        return Counter(
            word for text in texts for word in re.findall(r"\w+", text.casefold())
        )

    def histogram(texts):
        labels = np.asarray(vectorizer.transform(texts) @ topics.T).argmax(axis=1)
        return np.bincount(labels, minlength=topic_count).tolist()

    rng = np.random.default_rng(611)
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as stored:
        indexed = {
            key: value
            for key, value in zip(stored["ids"], stored["vectors"], strict=True)
        }
    for status, frame in (("training", admitted), ("evaluation", evaluation)):
        for source, group in frame.groupby("dataset_id"):
            result = {"source": source, "release_role": status, **describe(group)}
            bases = []
            sample = []
            for label, subset in group.groupby("model"):
                base = official[official.model.eq(label)]
                count = min(len(base), len(subset), 48)
                sample.append(
                    subset.iloc[rng.choice(len(subset), count, replace=False)]
                )
                bases.append(base.iloc[rng.choice(len(base), count, replace=False)])
            local = pd.concat(bases, ignore_index=True)
            other = pd.concat(sample, ignore_index=True)
            result["official_matched"] = describe(local)
            vc_a, vc_b = vocabulary(local.text), vocabulary(other.text)
            vocab = sorted(vc_a.keys() | vc_b.keys())
            result["vocabulary_js_distance"] = float(
                jensenshannon([vc_a[w] for w in vocab], [vc_b[w] for w in vocab])
            )
            result["official_lexical_topic_counts"] = histogram(local.text)
            result["source_lexical_topic_counts"] = histogram(other.text)
            result["common_prompt_openings"] = Counter(
                " ".join(value.casefold().split()[:2])
                for value in other.prompt_text.dropna()
            ).most_common(8)
            target = encode(
                other.text.tolist(), Path("artifacts/v2_2/neural_release/lusr")
            )
            lab = np.r_[local.model.to_numpy(), other.model.to_numpy()]
            prompt = np.r_[
                local.prompt_id.to_numpy(), other.prompt_ancestry_id.to_numpy()
            ]
            source_tag = np.r_[np.zeros(len(local)), np.ones(len(other))]
            arrays = normalize(np.vstack([[indexed[id_] for id_ in local.id], target]))
            similarity = arrays @ arrays.T
            similarity[
                (lab[:, None] != lab[None, :]) | (prompt[:, None] == prompt[None, :])
            ] = -np.inf
            found = np.isfinite(similarity).any(axis=1)
            predicted = source_tag[similarity.argmax(axis=1)]
            result["source_1nn_accuracy_class_matched"] = float(
                (predicted[found] == source_tag[found]).mean()
            )
            result["lusr_centroid_distance"] = float(
                1
                - (
                    normalize(arrays[: len(local)].mean(0, keepdims=True))
                    @ normalize(arrays[len(local) :].mean(0, keepdims=True)).T
                ).item()
            )
            result["diagnostic_samples_per_domain"] = len(local)
            rows.append(result)
            print(source, result["source_1nn_accuracy_class_matched"], flush=True)
    (REPORT / "domain_shift_measurements.json").write_text(
        json.dumps(
            {
                "seconds": perf_counter() - start,
                "official": describe(official),
                "sources": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
