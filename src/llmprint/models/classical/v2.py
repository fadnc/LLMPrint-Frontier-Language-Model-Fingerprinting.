"""V2 portable classical estimators."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from llmprint.features.stylometry import structure
from llmprint.features.v2 import StyleNeighborhood
from llmprint.models.classical.smoke import char_vector, logistic, word_vector


def build(name: str, config: dict, seed: int):
    """Configure a classifier whose learned transforms fit inside each fold."""
    if name == "contextual_linear":
        return make_pipeline(
            StyleNeighborhood(context=True), StandardScaler(), logistic(0.06)
        )
    if name in {"dense", "contextual"} or name.startswith("external_"):
        from catboost import CatBoostClassifier

        return make_pipeline(
            StyleNeighborhood(context=name == "contextual"),
            CatBoostClassifier(
                iterations=config["style_iterations"],
                depth=config["style_depth"],
                learning_rate=0.13,
                verbose=False,
                allow_writing_files=False,
                random_seed=seed,
                thread_count=config["threads"],
                auto_class_weights="Balanced",
            ),
        )
    if name == "lexical":
        views = [
            ("within_word", char_vector(2, 5, boundary=True)),
            ("word", word_vector(3)),
            ("structure", char_vector(2, 6, preprocessor=structure)),
            (
                "punctuation",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=2,
                    binary=True,
                    preprocessor=punctuation_shape,
                    max_features=16_000,
                ),
            ),
            (
                "style",
                make_pipeline(StyleNeighborhood(context=False), StandardScaler()),
            ),
        ]
        return make_pipeline(
            FeatureUnion(
                views,
                transformer_weights={
                    "within_word": 0.85,
                    "word": 1,
                    "structure": 0.8,
                    "punctuation": 0.35,
                    "style": 0.027,
                },
            ),
            logistic(3),
        )
    if name == "lusr":
        return make_pipeline(StandardScaler(), logistic(0.12))
    raise ValueError(f"Unknown V2 model {name}")


def punctuation_shape(text: str) -> str:
    """Keep punctuation and boundaries, with one token for each alphanumeric run."""
    import re

    return re.sub(r"[^\W_]+", "w", text, flags=re.UNICODE)
