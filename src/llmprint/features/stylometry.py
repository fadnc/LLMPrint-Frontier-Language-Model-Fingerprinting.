"""Text-only features that preserve original orthography."""

import math
import re
import unicodedata
from collections import Counter
from statistics import mean, pstdev

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b", re.UNICODE)
SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")
FUNCTION = frozenset(ENGLISH_STOP_WORDS) | {"don't", "it's", "i", "we", "you"}
MARKERS = (
    "however",
    "therefore",
    "moreover",
    "additionally",
    "thus",
    "instead",
    "although",
    "consequently",
    "ultimately",
    "finally",
    "meanwhile",
)
PUNCTUATION = "—–-:;()[]{}“”‘’\"',.!?…/\\#*_+=<>"
FORMATS = {
    "heading": r"(?m)^ {0,3}#{1,6} ",
    "bold": r"\*\*[^*\n]+\*\*|__[^_\n]+__",
    "italic": r"(?<!\*)\*[^*\n]+\*(?!\*)",
    "bullet": r"(?m)^\s*[-*•] ",
    "numbered": r"(?m)^\s*\d+[.)] ",
    "math": r"\$[^$\n]+\$|\\[([]",
    "code": r"\x60{1,3}",
    "paragraph_break": r"\n\s*\n",
}


def entropy(counts: Counter) -> float:
    """Return Shannon entropy in bits."""
    total = counts.total()
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def length_features(text: str) -> dict[str, float]:
    """Count words, characters, and approximate sentences."""
    return {
        "length_words": len(WORD.findall(text)),
        "length_chars": len(text),
        "length_sentences": sum(bool(s.strip()) for s in SENTENCE.findall(text)),
    }


def features(text: str) -> dict[str, float]:
    """Extract approximate linguistic and normalized formatting statistics."""
    words = [word.lower() for word in WORD.findall(text)]
    counts = Counter(words)
    chars = Counter(text)
    lengths = [len(word) for word in words]
    sentences = [WORD.findall(s.lower()) for s in SENTENCE.findall(text)]
    sentences = [sentence for sentence in sentences if sentence]
    sentence_lengths = [len(sentence) for sentence in sentences]
    word_count = max(len(words), 1)
    char_count = max(len(text), 1)
    sentence_count = max(len(sentences), 1)
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", word))) for word in words)
    values = length_features(text)
    values.update(
        {
            "word_mean": mean(lengths or [0]),
            "word_std": pstdev(lengths or [0]),
            "sentence_mean": mean(sentence_lengths or [0]),
            "sentence_std": pstdev(sentence_lengths or [0]),
            "lexical_diversity": len(counts) / word_count,
            "hapax_rate": sum(n == 1 for n in counts.values()) / word_count,
            "word_entropy": entropy(counts),
            "char_entropy": entropy(chars),
            "contraction_rate": sum("'" in w or "’" in w for w in words) / word_count,
            "rough_readability": 206.835
            - 1.015 * len(words) / sentence_count
            - 84.6 * syllables / word_count,
            "format_newlines": chars["\n"] / char_count,
            "format_tabs": chars["\t"] / char_count,
            "format_spaces": chars[" "] / char_count,
            "format_uppercase": sum(map(str.isupper, text)) / char_count,
            "digit_rate": sum(map(str.isdigit, text)) / char_count,
        }
    )
    values.update({f"punct_{char}": chars[char] / char_count for char in PUNCTUATION})
    values.update(
        {
            f"format_{name}": len(re.findall(pattern, text)) / sentence_count
            for name, pattern in FORMATS.items()
        }
    )
    values.update(
        {
            f"function_{word}": counts[word] / word_count
            for word in sorted(FUNCTION | set(MARKERS))
        }
    )
    for key, position in (("start", 0), ("end", -1)):
        tokens = Counter(sentence[position] for sentence in sentences)
        values.update(
            {
                f"{key}_{w}": tokens[w] / sentence_count
                for w in (
                    "i",
                    "it",
                    "the",
                    "in",
                    "this",
                    "but",
                    "and",
                    "you",
                    "however",
                )
            }
        )
    values.update(
        {f"word_len_{n}": lengths.count(n) / word_count for n in range(1, 13)}
    )
    categories = Counter(unicodedata.category(char)[0] for char in text)
    values.update({f"unicode_{cat}": categories[cat] / char_count for cat in "CLMNPSZ"})
    return values


def punctuation(text: str) -> str:
    """Keep Unicode punctuation, symbols, and whitespace."""
    return "".join(c for c in text if c.isspace() or unicodedata.category(c)[0] in "PS")


def structure(text: str) -> str:
    """Replace content words and numbers while preserving text structure."""
    replaced = WORD.sub(
        lambda m: m[0].lower() if m[0].lower() in FUNCTION else "W", text
    )
    return re.sub(r"\d+", "0", replaced)


def function_words(text: str) -> str:
    """Retain only function words."""
    return " ".join(w.lower() for w in WORD.findall(text) if w.lower() in FUNCTION)


def raw_char_grams(text: str, lower: int, upper: int):
    """Yield exact character windows, including repeated whitespace."""
    for size in range(lower, upper + 1):
        for start in range(len(text) - size + 1):
            yield text[start : start + size]
