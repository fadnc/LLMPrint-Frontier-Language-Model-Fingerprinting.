"""Descriptive stylometric exploration of official training passages."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.data.official import read_passages
from llmprint.features.stylometry import features

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def explore(data_dir: Path, reports: Path = Path("reports")) -> pd.DataFrame:
    """Write aggregate tables, prompt-adjusted tests, and descriptive figures."""
    frame = read_passages(data_dir / "train.csv", training=True)
    values = pd.DataFrame([features(text) for text in frame.text])
    frame["provider"] = frame.model.map(MODEL_TO_PROVIDER)
    tables, figures = reports / "tables", reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    selected = [
        "length_words",
        "word_mean",
        "sentence_mean",
        "sentence_std",
        "lexical_diversity",
        "word_entropy",
        "char_entropy",
        "contraction_rate",
        "rough_readability",
        "punct_—",
        "punct_-",
        "punct_:",
        "punct_;",
        "punct_(",
        "format_newlines",
        "format_heading",
        "format_bold",
        "format_bullet",
        "format_code",
    ]
    values.groupby(frame.model).agg(["mean", "std"]).to_csv(
        tables / "eda_model_features.csv"
    )
    values.groupby(frame.provider).agg(["mean", "std"]).to_csv(
        tables / "eda_provider_features.csv"
    )
    values[selected].corr().to_csv(tables / "eda_feature_correlations.csv")

    # Remove prompt means, then adjust for prompt-centered log passage length.
    measured = values[selected[1:]]
    centered = measured - measured.groupby(frame.prompt_id).transform("mean")
    log_length = np.log1p(values.length_words)
    length = log_length - log_length.groupby(frame.prompt_id).transform("mean")
    residual = centered - np.outer(length, length @ centered / (length @ length))
    # Permutations preserve the prompt design and test the between-model sum of squares.
    codes = pd.Categorical(frame.model, categories=MODEL_LABELS).codes
    prompt_rows = list(frame.groupby("prompt_id").indices.values())
    counts = np.bincount(codes)
    matrix = residual.to_numpy()

    def effect(labels):
        membership = np.eye(len(MODEL_LABELS))[labels]
        return ((membership.T @ matrix) ** 2 / counts[:, None]).sum(axis=0)

    from threadpoolctl import threadpool_limits

    observed = effect(codes)
    exceed = np.zeros(len(observed))
    rng = np.random.default_rng(42)
    with threadpool_limits(limits=2):
        for _ in range(399):
            permuted = codes.copy()
            for rows in prompt_rows:
                permuted[rows] = rng.permutation(codes[rows])
            exceed += effect(permuted) >= observed
    p_values = (1 + exceed) / 400
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum.accumulate(
        (p_values[order] * len(order) / np.arange(1, len(order) + 1))[::-1]
    )[::-1].clip(max=1)
    total = (matrix**2).sum(axis=0)
    eta = np.divide(observed, total, out=np.zeros_like(total), where=total > 0)
    tests = pd.DataFrame(
        {
            "feature": measured.columns,
            "prompt_length_adjusted_eta_squared": eta,
            "permutation_p": p_values,
            "bh_q": adjusted,
        }
    ).sort_values("prompt_length_adjusted_eta_squared", ascending=False)
    tests.to_csv(tables / "eda_prompt_adjusted.csv", index=False)

    plot_data = frame[["model", "provider"]].join(values[selected])
    pca = PCA(2, random_state=42)
    components = pca.fit_transform(StandardScaler().fit_transform(values[selected]))
    pca_frame = plot_data[["model", "provider"]].assign(
        PC1=components[:, 0], PC2=components[:, 1]
    )
    pca_frame.to_csv(tables / "eda_pca.csv", index=False)
    sns.set_theme(style="whitegrid")

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(figures / f"{name}.png", dpi=135)
        plt.close()

    plt.figure(figsize=(10, 6))
    sns.countplot(data=frame, y="model", order=MODEL_LABELS)
    save("class_distribution")
    plt.figure(figsize=(13, 7))
    sns.heatmap(
        pd.crosstab(frame.prompt_id, frame.model).loc[:, list(MODEL_LABELS)],
        yticklabels=False,
        cbar=False,
    )
    save("prompt_model_coverage")
    plt.figure(figsize=(10, 7))
    sns.boxplot(data=plot_data, x="length_words", y="model", order=MODEL_LABELS)
    save("passage_length")
    plt.figure(figsize=(10, 7))
    punct = values.filter(regex=r"^punct_").groupby(frame.model).mean()
    punct = punct.loc[:, punct.std() > 0]
    sns.heatmap((punct - punct.mean()) / punct.std(), cmap="vlag", center=0)
    save("punctuation_fingerprints")
    plt.figure(figsize=(10, 7))
    sns.boxplot(data=plot_data, x="format_newlines", y="provider")
    save("provider_newlines")
    plt.figure(figsize=(12, 9))
    sns.heatmap(values[selected].corr(), cmap="vlag", center=0)
    save("stylometric_correlations")
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=pca_frame, x="PC1", y="PC2", hue="provider", alpha=0.5, s=18)
    save("exploratory_pca")
    plt.figure(figsize=(9, 7))
    sns.barplot(data=tests, y="feature", x="prompt_length_adjusted_eta_squared")
    save("feature_separability")
    (reports / "stylometric_eda.md").write_text(
        "# Stylometric exploration\n\nStrongest prompt- and length-adjusted associations\n\n"
        + "\n".join(
            f"- `{row.feature}` — η² {row.prompt_length_adjusted_eta_squared:.3f}, "
            f"BH q {row.bh_q:.3f}"
            for row in tests.head(8).itertuples()
        )
        + f"\n\nThe first two descriptive PCA components explain "
        f"{pca.explained_variance_ratio_.sum():.1%} of selected standardized feature variance. "
        "PCA and the inferential diagnostics are exploratory and are unused by the classifiers.\n",
        encoding="utf-8",
    )
    return tests
