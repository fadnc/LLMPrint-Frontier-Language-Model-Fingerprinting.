"""Style features and batch-local topic neighborhoods."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from llmprint.features.stylometry import WORD, features

PROBES = (
    "the",
    "a",
    "that",
    "which",
    "of",
    "we",
    "our",
    "this",
    "its",
    "and",
    "as",
    "can",
    "but",
    "not",
    "rather",
    "than",
    "more",
    "into",
    "by",
    "with",
    "when",
    "while",
    "is",
)
MARKS = ("—", "–", "-", ":", ";", ",", ".", "?", "!", "(", ")", "'", "’", '"', "“", "”")
OPENERS = (
    "in",
    "the",
    "a",
    "this",
    "we",
    "imagine",
    "consider",
    "as",
    "it",
    "what",
    "to",
)


@lru_cache(maxsize=3200)
def detailed_style(text: str) -> dict[str, float]:
    """Preserve strong surface cues and add rates for local context and rhythm."""
    values = features(text)
    words = [m.group().casefold() for m in WORD.finditer(text)]
    n = max(len(words), 1)
    sentences = [
        WORD.findall(part.casefold()) for part in re.split(r"[.!?]+|\n+", text)
    ]
    sentences = [row for row in sentences if row]
    starts = Counter(row[0] for row in sentences)
    for opener in OPENERS:
        values[f"doc_open_{opener}"] = float(bool(words) and words[0] == opener)
        values[f"sent_open_{opener}"] = starts[opener] / max(len(sentences), 1)
    for mark in MARKS:
        escaped = re.escape(mark)
        values[f"count_{mark}"] = text.count(mark)
        values[f"space_left_{mark}"] = len(re.findall(r" " + escaped, text)) / n
        values[f"space_right_{mark}"] = len(re.findall(escaped + r" ", text)) / n
        values[f"first_half_{mark}"] = text[: len(text) // 2].count(mark) / n
    for probe in PROBES:
        values[f"first_{probe}"] = words[: n // 3].count(probe) / n
        values[f"last_{probe}"] = words[-max(n // 3, 1) :].count(probe) / n
    values["digits"] = sum(c.isdigit() for c in text)
    values["capital_words"] = len(re.findall(r"\b[A-Z][A-Za-z]+\b", text))
    values["median_sentence_length"] = (
        float(np.median([len(s) for s in sentences])) if sentences else 0
    )
    values["first_sentence_length"] = len(sentences[0]) if sentences else 0
    values["last_sentence_length"] = len(sentences[-1]) if sentences else 0
    return values


def neighborhood(vectors: sparse.csr_matrix, k: int = 15) -> sparse.csr_matrix:
    """Return text-only neighbor weights without self edges or fixed label counts."""
    n = vectors.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    indices, weights = [], []
    transpose = vectors.T.tocsr()
    for start in range(0, n, 128):
        similarities = (vectors[start : start + 128] @ transpose).toarray()
        rows = np.arange(len(similarities))
        similarities[rows, start + rows] = -1
        neighbors = np.argpartition(similarities, n - k, axis=1)[:, -k:]
        scores = np.take_along_axis(similarities, neighbors, axis=1)
        # Similarity-weighted soft neighborhoods tolerate missing or mixed prompt peers.
        squared = np.where(scores >= 0.09, np.maximum(scores, 0) ** 3, 0)
        weights.extend(squared / np.maximum(squared.sum(axis=1, keepdims=True), 1e-9))
        indices.extend(neighbors)
    return sparse.csr_matrix(
        (
            np.asarray(weights).ravel(),
            np.asarray(indices).ravel(),
            np.arange(n + 1) * k,
        ),
        shape=(n, n),
    )


class StyleNeighborhood(TransformerMixin, BaseEstimator):
    """Augment stylometry with deviations from text-inferred topic peers."""

    def __init__(self, context: bool = True):
        self.context = context

    def fit(self, texts, y=None):
        """Fit feature schemas and topic vocabulary from training passages."""
        self.style_ = DictVectorizer(sparse=False, dtype=np.float32).fit(
            map(detailed_style, texts)
        )
        if self.context:
            self.topic_ = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=2,
                sublinear_tf=True,
                max_features=35_000,
                dtype=np.float32,
            ).fit(texts)
        return self

    def transform(self, texts) -> np.ndarray:
        """Compute dependent features over one unlabeled inference batch."""
        raw = self.style_.transform(map(detailed_style, texts))
        if not self.context:
            return raw
        weights = neighborhood(self.topic_.transform(texts))
        occupied = np.asarray(weights.sum(axis=1)).ravel() > 0
        peer_mean = weights @ raw
        residual = np.where(occupied[:, None], raw - peer_mean, 0)
        ranks = np.zeros_like(raw)
        for i in np.flatnonzero(occupied):
            lo, hi = weights.indptr[i : i + 2]
            peers = raw[weights.indices[lo:hi]]
            w = weights.data[lo:hi]
            ranks[i] = w @ ((raw[i] > peers) + 0.5 * (raw[i] == peers)) - 0.5
        return np.column_stack([raw, residual, ranks])
