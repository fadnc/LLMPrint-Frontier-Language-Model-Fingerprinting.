"""Create and exercise repeated, nested, topic and source holdout environments."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from llmprint.constants import MODEL_TO_PROVIDER
from llmprint.data.official import grouped_folds
from llmprint.training.v2 import load_data

REPORT = Path("reports/v4")


def topic_groups(frame):
    """Define evaluation-only topics from hashed prompt-average word content."""
    codes, groups = pd.factorize(frame.prompt_id, sort=True)
    vectorize = HashingVectorizer(
        stop_words="english", n_features=2**15, dtype=np.float32
    )
    matrix = vectorize.transform(frame.text)
    prototypes = normalize(
        np.vstack(
            [np.asarray(matrix[codes == j].mean(0)).ravel() for j in range(len(groups))]
        )
    )
    semantic = normalize(TruncatedSVD(24, random_state=42).fit_transform(prototypes))
    topic = KMeans(n_clusters=5, n_init=20, random_state=42).fit_predict(semantic)
    table = pd.DataFrame({"prompt_id": groups, "topic_cluster": topic})
    table.to_csv(REPORT / "topic_assignments.csv", index=False)
    return topic[codes], silhouette_score(semantic, topic, metric="cosine")


def record(rows, env, candidate, labels, predicted, seed=None, fold=None):
    rows.append(
        {
            "environment": env,
            "candidate": candidate,
            "seed": seed,
            "fold": fold,
            "rows": len(labels),
            "classes": len(np.unique(labels)),
            "balanced_accuracy": balanced_accuracy_score(labels, predicted),
            "macro_f1": f1_score(labels, predicted, average="macro"),
        }
    )


def fit_sparse(x, labels):
    return SGDClassifier(
        loss="log_loss", alpha=0.0003, max_iter=100, random_state=42
    ).fit(x, labels)


def main():
    cfg = yaml.safe_load(Path("configs/v4/evaluation.yaml").read_text())
    frame, old = load_data()
    with np.load("artifacts/v2/embeddings/official_lusr.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], frame.id)
        vectors = cache["vectors"]
    y, ancestry = frame.model.to_numpy(), frame.prompt_id.to_numpy()
    rows = []
    with threadpool_limits(limits=2):
        topic, silhouette = topic_groups(frame)
        # These runs exercise the new split machinery with a frozen LUSR linear probe.
        settings = [
            ("repeated", seed, grouped_folds(frame, seed)) for seed in cfg["seeds"]
        ]
        settings += [("nested", 42, old), ("topic_holdout", 42, topic)]
        for environment, seed, assignments in settings:
            predicted = np.empty(len(y), dtype=object)
            for fold in np.unique(assignments):
                val = assignments == fold
                train = np.flatnonzero(~val)
                if set(ancestry[train]) & set(ancestry[val]):
                    raise ValueError("Training and validation ancestry overlap")
                if len(np.unique(y[val])) != 18:
                    raise ValueError("Outer fold is missing an exact class")
                c = 0.12
                if environment == "nested":
                    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
                    splits = list(
                        inner.split(vectors[train], y[train], ancestry[train])
                    )
                    candidates = (0.03, 0.12, 0.48)

                    def validation_score(c, splits=splits, train=train):
                        scores = []
                        for tr, va in splits:
                            model = make_pipeline(
                                StandardScaler(), LogisticRegression(C=c, max_iter=700)
                            )
                            model.fit(vectors[train[tr]], y[train[tr]])
                            scores.append(
                                balanced_accuracy_score(
                                    y[train[va]], model.predict(vectors[train[va]])
                                )
                            )
                        return np.mean(scores)

                    c = max(candidates, key=validation_score)
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=c, max_iter=700)
                )
                model.fit(vectors[train], y[train])
                predicted[val] = model.predict(vectors[val])
                record(
                    rows,
                    environment,
                    "LUSR_linear_probe",
                    y[val],
                    predicted[val],
                    seed,
                    int(fold),
                )
                rows[-1]["selected_c"] = c
            record(rows, environment, "LUSR_linear_probe", y, predicted, seed, "pooled")
            print(
                f"{environment} {seed}: {rows[-1]['balanced_accuracy']:.4f}", flush=True
            )
        text = HashingVectorizer(
            n_features=2**16, ngram_range=(1, 2), dtype=np.float32
        ).transform(frame.text)
        for name, target in (
            ("exact_model_probe", frame.model),
            ("provider_probe", frame.model.map(MODEL_TO_PROVIDER)),
            ("corpus_topic_probe", pd.Series(topic)),
        ):
            pred = np.empty(
                len(y), dtype=object if name != "corpus_topic_probe" else int
            )
            for fold in range(5):
                val = old == fold
                pred[val] = fit_sparse(text[~val], target[~val]).predict(text[val])
            record(rows, "nuisance_probe", name, target.to_numpy(), pred)
        # Closed-set prompt recognition by holding out author models, a diagnostic only.
        prompt_prediction = np.empty(len(y), dtype=object)
        for train, val in GroupKFold(3).split(text, ancestry, groups=y):
            prompt_prediction[val] = fit_sparse(text[train], ancestry[train]).predict(
                text[val]
            )
        record(
            rows,
            "seen_prompt_held_out_author_probe",
            "prompt_identity",
            ancestry,
            prompt_prediction,
        )

        source = pd.read_parquet("artifacts/v3_1a/claude_screened.parquet")
        labels = set(source.model)
        reference = frame[frame.model.isin(labels)].assign(
            domain="official", group=lambda x: "official/" + x.prompt_id
        )
        # Draw whole complete external prompt families and keep all their rows.
        coverage = source.groupby("ancestry").model.nunique()
        sampled = coverage[coverage.eq(len(labels))].sample(n=150, random_state=42)
        selected = source[source.ancestry.isin(sampled.index)].assign(
            domain="external", group=lambda x: "external/" + x.ancestry
        )
        merged = pd.concat([reference, selected], ignore_index=True)
        features = HashingVectorizer(
            n_features=2**16, ngram_range=(1, 2), dtype=np.float32
        ).transform(merged.text)
        domain = merged.domain.to_numpy()
        model = merged.model.to_numpy()
        foldgen = StratifiedGroupKFold(5, shuffle=True, random_state=42)
        pred = np.empty(len(merged), dtype=object)
        for train, test in foldgen.split(features, domain, merged.group):
            pred[test] = fit_sparse(features[train], domain[train]).predict(
                features[test]
            )
        record(
            rows,
            "ancestry_grouped_claude_source_probe",
            "source_identity",
            domain,
            pred,
        )
        for target in ("official", "external"):
            test = domain == target
            fitted = fit_sparse(features[~test], model[~test])
            record(
                rows,
                "external_source_holdout",
                f"train_other_test_{target}",
                model[test],
                fitted.predict(features[test]),
            )
    pd.DataFrame(rows).to_csv(REPORT / "fresh_split_probes.csv", index=False)
    print(f"Exploratory topic cosine silhouette: {silhouette:.4f}", flush=True)
    print(
        pd.DataFrame(rows)
        .query("fold == 'pooled' or fold.isna()")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
