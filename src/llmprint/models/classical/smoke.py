"""Fold-local estimators for the smoke experiments."""

from functools import lru_cache, partial

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from llmprint.constants import MODEL_TO_PROVIDER
from llmprint.features import stylometry

cached_features = lru_cache(maxsize=3000)(stylometry.features)


def style_rows(texts, exclude=()):
    """Extract dense features and apply the configured ablation."""
    return [
        {k: v for k, v in cached_features(text).items() if not k.startswith(exclude)}
        for text in texts
    ]


def char_vector(lower=3, upper=5, boundary=False, preprocessor=None):
    """Build a capped sparse character vocabulary."""
    analyzer = (
        "char_wb"
        if boundary
        else partial(stylometry.raw_char_grams, lower=lower, upper=upper)
    )
    if preprocessor is not None:
        analyzer = partial(
            transformed_grams, transform=preprocessor, lower=lower, upper=upper
        )
    ngrams = {"ngram_range": (lower, upper)} if boundary else {}
    return TfidfVectorizer(
        analyzer=analyzer,
        lowercase=False,
        **ngrams,
        min_df=2,
        max_features=60_000,
        sublinear_tf=True,
    )


def transformed_grams(text, transform, lower, upper):
    """Apply a deterministic text representation before extracting n-grams."""
    return stylometry.raw_char_grams(transform(text), lower, upper)


def word_vector(upper=2, preprocessor=None):
    """Build a case-sensitive word vocabulary with punctuation tokens."""
    return TfidfVectorizer(
        ngram_range=(1, upper),
        lowercase=False,
        min_df=2,
        max_features=55_000,
        sublinear_tf=True,
        token_pattern=r"(?u)\w+|[^\w\s]",
        preprocessor=preprocessor,
    )


def style_transform(exclude=()):
    """Vectorize selected dense features."""
    return make_pipeline(
        FunctionTransformer(partial(style_rows, exclude=exclude)),
        DictVectorizer(sparse=False),
    )


def logistic(c=4.0):
    """Fit class-balanced sparse one-versus-rest logistic regression."""
    return OneVsRestClassifier(
        LogisticRegression(
            C=c,
            solver="liblinear",
            class_weight="balanced",
            max_iter=500,
        )
    )


class Hierarchy(ClassifierMixin, BaseEstimator):
    """Factor the exact-model probability into provider and within-provider terms."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, texts, y):
        texts = np.asarray(texts)
        y = np.asarray(y)
        providers = np.asarray([MODEL_TO_PROVIDER[label] for label in y])
        self.classes_ = np.unique(y)
        self.provider_ = clone(self.estimator).fit(texts, providers)
        self.children_ = {}
        for provider in self.provider_.classes_:
            mask = providers == provider
            labels = np.unique(y[mask])
            if len(labels) > 1:
                self.children_[provider] = clone(self.estimator).fit(
                    texts[mask], y[mask]
                )
        return self

    def predict_proba(self, texts):
        router = self.provider_.predict_proba(texts)
        result = np.zeros((len(texts), len(self.classes_)))
        for idx, provider in enumerate(self.provider_.classes_):
            child = self.children_.get(provider)
            if child is None:
                columns = [
                    i
                    for i, label in enumerate(self.classes_)
                    if MODEL_TO_PROVIDER[label] == provider
                ]
                result[:, columns] = router[:, idx, None]
            else:
                columns = np.searchsorted(self.classes_, child.classes_)
                result[:, columns] = router[:, idx, None] * child.predict_proba(texts)
        return result


def build(name: str, seed: int, threads: int, labels=None, groups=None):
    """Build one configured estimator, including grouped SVM calibration."""
    if name in {"uniform", "majority"}:
        strategy = "uniform" if name == "uniform" else "most_frequent"
        return DummyClassifier(strategy=strategy, random_state=seed)
    lexical = {
        "character": char_vector,
        "character_wide": partial(char_vector, 2, 6),
        "char_boundary": partial(char_vector, 3, 5, boundary=True),
        "word": word_vector,
        "word_trigram": partial(word_vector, 3),
        "punctuation": partial(char_vector, 2, 5, preprocessor=stylometry.punctuation),
        "structure": partial(char_vector, 2, 5, preprocessor=stylometry.structure),
        "function": partial(word_vector, 3, preprocessor=stylometry.function_words),
    }
    if name in lexical:
        return make_pipeline(lexical[name](), logistic())
    if name == "svm":
        splits = list(
            StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(
                labels,
                labels,
                groups,
            )
        )
        estimator = make_pipeline(
            char_vector(),
            LinearSVC(
                C=1,
                class_weight="balanced",
                random_state=seed,
            ),
        )
        return CalibratedClassifierCV(estimator, cv=splits, ensemble=True)
    if name in {"combined", "fused"}:
        blocks = [("char", char_vector()), ("word", word_vector())]
        weights = None
        if name == "fused":
            blocks.append(("style", make_pipeline(style_transform(), StandardScaler())))
            weights = {"char": 1, "word": 1, "style": 0.04}
        return make_pipeline(
            FeatureUnion(blocks, transformer_weights=weights), logistic()
        )
    if name == "length":
        return make_pipeline(
            FunctionTransformer(length_rows),
            DictVectorizer(sparse=False),
            StandardScaler(),
            logistic(),
        )
    if name == "trees":
        return make_pipeline(
            style_transform(),
            ExtraTreesClassifier(
                n_estimators=240,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        )
    if name == "catboost":
        from catboost import CatBoostClassifier

        return make_pipeline(
            style_transform(),
            CatBoostClassifier(
                iterations=300,
                depth=5,
                learning_rate=0.1,
                verbose=False,
                allow_writing_files=False,
                random_seed=seed,
                thread_count=threads,
            ),
        )
    exclusions = {
        "style": (),
        "style_no_length": ("length_",),
        "style_no_punctuation": ("punct_", "unicode_P"),
        "style_no_format": ("format_",),
        "style_c_low": (),
    }
    if name in exclusions:
        c = 0.15 if name == "style_c_low" else 4
        return make_pipeline(
            style_transform(exclusions[name]), StandardScaler(), logistic(c)
        )
    if name == "hierarchy":
        return Hierarchy(make_pipeline(style_transform(), StandardScaler(), logistic()))
    if name in {"frozen", "frozen_fused"}:
        from llmprint.features.embeddings import frozen_embeddings

        frozen = FunctionTransformer(frozen_embeddings)
        if name == "frozen_fused":
            frozen = FeatureUnion(
                [
                    ("frozen", frozen),
                    ("style", make_pipeline(style_transform(), StandardScaler())),
                ],
                transformer_weights={"frozen": 1, "style": 0.04},
            )
        return make_pipeline(frozen, logistic())
    raise ValueError(f"Unknown experiment {name}")


def length_rows(texts):
    """Convert texts into length-only dictionaries."""
    return [stylometry.length_features(text) for text in texts]
