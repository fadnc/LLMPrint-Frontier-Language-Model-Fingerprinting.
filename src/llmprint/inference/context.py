"""Soft candidate reranking over text-only neighborhoods."""

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from llmprint.features.v2 import neighborhood


def topic_vectorizer():
    """Build the training-side topic representation used at inference."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True,
        max_features=35_000,
        dtype=np.float32,
    )


def rerank(probability: np.ndarray, graph, strength: float = 1.2) -> np.ndarray:
    """Downweight repeated candidates among strongly related passages.

    Every label stays available for every passage. The operation uses neither
    fixed group cardinalities nor a target class distribution.
    """
    original = np.log(np.clip(probability, 1e-9, 1))
    p = probability
    for _ in range(4):
        prevalence = graph @ p
        updated = softmax(original - strength * np.log1p(16 * prevalence), axis=1)
        p = 0.35 * p + 0.65 * updated
    return p


def apply_reranker(vectorizer, texts, probabilities, strength: float = 1.2):
    """Apply soft topic correction to the entire unlabeled inference batch."""
    return rerank(probabilities, neighborhood(vectorizer.transform(texts)), strength)
