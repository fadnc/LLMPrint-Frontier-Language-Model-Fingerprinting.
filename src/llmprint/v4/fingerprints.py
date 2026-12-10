"""Independent passage fingerprints with no batch-level state."""

import math
import re
import zlib
from collections import Counter

import numpy as np

from llmprint.features.v2 import detailed_style

WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
CUES = (
    "however",
    "therefore",
    "for example",
    "in other words",
    "might",
    "perhaps",
    "arguably",
    "certainly",
    "in conclusion",
    "moreover",
    "instead",
    "because",
    "we",
    "our",
    "you",
    "your",
    "i",
    "my",
    "it is important",
    "consider",
    "in practice",
    "in fact",
    "even so",
    "on the other hand",
)


def entropy(counts: Counter) -> float:
    total = counts.total()
    return (
        -sum((n / total) * math.log2(n / total) for n in counts.values())
        if total
        else 0.0
    )


def fingerprints(text: str) -> dict:
    """Preserve original text while deriving fixed-size feature families."""
    lower = text.casefold()
    tokens = WORDS.findall(lower)
    size = max(len(tokens), 1)
    lengths = np.array(list(map(len, tokens)) or [0])
    counts = Counter(tokens)
    sentences = [WORDS.findall(part) for part in re.split(r"[.!?]+\s*", text)]
    sentence_lengths = np.array([len(x) for x in sentences if x] or [0])
    encoded = text.encode("utf-8")
    windows = [entropy(Counter(lower[i : i + 64])) for i in range(0, len(lower), 64)]
    return {
        "length": {
            "words": len(tokens),
            "chars": len(text),
            "sentences": len(sentence_lengths),
        },
        "style": {
            **detailed_style(text),
            "sentence_length_sd": float(sentence_lengths.std()),
            "paragraph_count": len(text.split("\n\n")),
            "markdown_headings": len(re.findall(r"(?m)^\s*#{1,6} ", text)),
            "bullets": len(re.findall(r"(?m)^\s*(?:[-*+] |\d+[.)] )", text)),
            "fences": text.count("```"),
            "bold": text.count("**"),
            "contractions": sum("'" in word or "’" in word for word in tokens) / size,
        },
        "discourse": {
            token: len(re.findall(rf"(?<!\w){re.escape(token)}(?!\w)", lower)) / size
            for token in CUES
        },
        "statistics": {
            "char_entropy": entropy(Counter(text)),
            "word_entropy": entropy(counts),
            "entropy_window_sd": float(np.std(windows)) if windows else 0.0,
            "compression_ratio": len(zlib.compress(encoded)) / max(len(encoded), 1),
            "type_token_ratio": len(counts) / size,
            "hapax_ratio": sum(n == 1 for n in counts.values()) / size,
            "most_repeated": max(counts.values(), default=0) / size,
            "word_length_mean": float(lengths.mean()),
            "word_length_sd": float(lengths.std()),
            "word_length_p90": float(np.quantile(lengths, 0.9)),
            "sentence_length_cv": float(
                sentence_lengths.std() / max(1, sentence_lengths.mean())
            ),
        },
    }


def pos_sequence(text: str) -> str:
    """Tag English text with the externally pinned, offline NLTK model."""
    from nltk import pos_tag
    from nltk.tokenize import TreebankWordTokenizer

    tokens = TreebankWordTokenizer().tokenize(text)
    return " ".join(tag for _, tag in pos_tag(tokens))
