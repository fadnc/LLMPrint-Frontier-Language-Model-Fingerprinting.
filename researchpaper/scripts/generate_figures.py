"""Generate evidence-linked manuscript figures from archived project files."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)

classes = pd.read_csv(ROOT / "reports" / "tables" / "class_distribution.csv")
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(np.arange(len(classes)), classes["rows"], color="#2878B5")
ax.set_xticks(np.arange(len(classes)), classes["model"], rotation=70, ha="right", fontsize=7)
ax.set_ylabel("Training passages")
ax.set_title("Official training-set class support")
ax.set_ylim(0, max(classes["rows"]) * 1.08)
ax.grid(axis="y", alpha=.2)
save(fig, "class_distribution")

train = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
length = train["text"].fillna("").astype(str).str.split().str.len()
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.hist(length, bins=np.arange(0, 301, 10), color="#55A868", edgecolor="white")
ax.axvline(length.median(), color="#C44E52", linestyle="--", label=f"Median = {length.median():.0f}")
ax.set(xlabel="Whitespace-delimited words", ylabel="Passages", title="Official passage-length distribution")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)
save(fig, "passage_length")

raw, unique, admitted, lockbox = 491841, 404002, 21386, 300
fig, ax = plt.subplots(figsize=(6.8, 3.8))
labels = ["Raw external\nrows", "Unique normalized\npassages", "Tier A admitted\ntraining", "Tier B locked\nClaude cohort"]
values = [raw, unique, admitted, lockbox]
colors = ["#4C72B0", "#4C72B0", "#55A868", "#C44E52"]
ax.bar(labels, values, color=colors)
for i, val in enumerate(values): ax.text(i, val + raw * .012, f"{val:,}", ha="center", fontsize=8)
ax.set_ylabel("Records (log scale)")
ax.set_yscale("log")
ax.set_title("V6 external-data audit counts")
ax.grid(axis="y", alpha=.18)
save(fig, "external_screening_funnel")

hist = pd.read_csv(PAPER / "tables" / "generated" / "historical_release_data.csv")
scored = hist.dropna(subset=["public_ba"])
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(np.arange(len(scored)), scored["public_ba"], marker="o", color="#2878B5", linewidth=1.8)
ax.axhline(.6, color="#C44E52", linestyle="--", linewidth=1, label="0.600 milestone")
ax.set_xticks(np.arange(len(scored)), scored["release"], rotation=45, ha="right")
ax.set_ylabel("Kaggle public balanced accuracy")
ax.set_ylim(.30, .64)
ax.set_title("Verified public submission history")
ax.grid(axis="y", alpha=.2)
ax.legend(frameon=False)
save(fig, "public_progression")

comp = pd.read_csv(ROOT / "reports" / "v4" / "validation_comparison.csv")
base_rows = comp[(comp["seed"] == 42) & comp["environment"].isin(["original", "singleton"])]
wide = base_rows.pivot(index="variant", columns="environment", values="balanced_accuracy")
ordered = [v for v in ["B", "C", "D", "E", "V3", "V3.1a"] if v in wide.index]
fig, ax = plt.subplots(figsize=(7.2, 4))
x = np.arange(len(ordered))
ax.plot(x, wide.loc[ordered, "original"] * 100, "o-", label="Original grouped batch", color="#2878B5")
ax.plot(x, wide.loc[ordered, "singleton"] * 100, "s--", label="Singleton replay", color="#C44E52")
ax.set_xticks(x, ordered)
ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("Batch-composition sensitivity on held-out examples")
ax.grid(axis="y", alpha=.2)
ax.legend(frameon=False)
save(fig, "batch_sensitivity")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(scored["local_grouped_ba_percent"], scored["public_ba"] * 100, color="#4C72B0")
for row in scored.itertuples():
    if pd.notna(row.local_grouped_ba_percent):
        ax.annotate(row.release, (row.local_grouped_ba_percent, row.public_ba * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(xlabel="Archived grouped BA (%)", ylabel="Kaggle public BA (%)", title="Internal and public scores (protocols differ)")
ax.grid(alpha=.2)
save(fig, "validation_public_comparison")

cm = pd.read_csv(ROOT / "reports" / "v5" / "confusion_matrix.csv", index_col=0)
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=90, fontsize=6)
ax.set_yticks(range(len(cm.index)), cm.index, fontsize=6)
ax.set(xlabel="Predicted model", ylabel="True model", title="V5 archived out-of-fold confusion counts")
fig.colorbar(im, ax=ax, label="Passages")
save(fig, "v5_confusion_matrix")

likelihood = pd.read_csv(ROOT / "reports" / "v6_1" / "likelihood_feature_ablation.csv")
orig = likelihood[likelihood["environment"] == "original"].copy()
orig = orig[orig["feature_set"].isin(["flash_24", "glm53_24", "raw_concat_48", "paired_61", "relative_11", "simple_relative_6"])]
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(orig))
ax.bar(x - .18, orig["conditional_ba"] * 100, width=.36, label="Conditional GLM-pair BA", color="#C44E52")
ax.bar(x + .18, orig["fused_balanced_accuracy"] * 100, width=.36, label="Exploratory full 18-class fusion BA", color="#4C72B0")
ax.set_xticks(x, orig["feature_set"], rotation=20, ha="right")
ax.set_ylabel("Balanced accuracy (%)")
ax.set_title("PB115 likelihood feature ablation")
ax.grid(axis="y", alpha=.2)
ax.legend(frameon=False, fontsize=8)
save(fig, "likelihood_ablation")

v5 = pd.read_csv(ROOT / "reports" / "v6" / "training" / "baseline_metrics.csv")
base = v5[v5["environment"] == "original"].iloc[0]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.bar(["Exact model\n(18 classes)", "Provider\n(6 groups)"],
       [base["balanced_accuracy"] * 100, base["provider_accuracy"] * 100],
       color=["#4C72B0", "#55A868"])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("V5 exact-model versus provider accuracy")
ax.grid(axis="y", alpha=.2)
save(fig, "provider_vs_model")

print(f"Generated figures in {OUT}")
