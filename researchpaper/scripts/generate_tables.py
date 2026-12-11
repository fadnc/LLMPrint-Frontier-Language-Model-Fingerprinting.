"""Generate manuscript tables from versioned project records."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "tables" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

RELEASES = [
    ("V1", 34.56, 0.348, "59567909", "five-fold prompt-grouped baseline"),
    ("V2", 46.60, None, "59573567", "hidden scoring failed"),
    ("V2.1", None, None, "59574553", "hidden scoring failed"),
    ("V2.2-A", 37.38, 0.359, "59600748", "lexical ensemble"),
    ("V2.2-B", 40.23, 0.398, "59604234", "frozen LUSR addition"),
    ("V2.2-C", 40.67, 0.387, "59605185", "contrastive head"),
    ("V2.2-D", 46.60, 0.374, "59624598", "topic-neighbor reranking"),
    ("V2.2-E", 44.60, 0.357, "59626558", "reranking without contrastive head"),
    ("V3", 44.82, 0.371, "59627476", "topic-residual representation"),
    ("V3.1a", 45.34, 0.373, "59628151", "Claude specialist"),
    ("V4", 42.04, 0.401, "59639863", "independent LUAR + specialist"),
    ("V5", 42.97, 0.409, "59683300", "pooled Claude specialist"),
    ("V6", 44.75, 0.419, "59699955", "multi-layer Claude + Google"),
    ("V7 UltraBERT", None, 0.393, "59701815", "lineage score rejected"),
    ("V7 Qwen3", None, 0.586, "59707527", "no unbiased OOF score"),
]

with (OUT / "historical_release_data.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["release", "local_grouped_ba_percent", "public_ba", "submission_id", "notes"])
    writer.writerows(RELEASES)

rows = [
    ("V1", r"34.56\%", "0.348", "59567909", "Verified"),
    ("V2", r"46.60\%", "--", "59573567", "Hidden scoring failed"),
    ("V2.1", "--", "--", "59574553", "Hidden scoring failed"),
    ("V2.2-A", r"37.38\%", "0.359", "59600748", "Verified"),
    ("V2.2-B", r"40.23\%", "0.398", "59604234", "Verified"),
    ("V2.2-C", r"40.67\%", "0.387", "59605185", "Verified"),
    ("V2.2-D", r"46.60\%", "0.374", "59624598", "Verified"),
    ("V2.2-E", r"44.60\%", "0.357", "59626558", "Verified"),
    ("V3", r"44.82\%", "0.371", "59627476", "Verified"),
    ("V3.1a", r"45.34\%", "0.373", "59628151", "Verified"),
    ("V4", r"42.04\%", "0.401", "59639863", "Verified"),
    ("V5", r"42.97\%", "0.409", "59683300", "Verified"),
    ("V6", r"44.75\%", "0.419", "59699955", "Verified"),
    ("V7 UltraBERT", "--", "0.393", "59701815", "Not promoted"),
    ("V7 Qwen3", "--", "0.586", "59707527", "Champion; no valid local OOF"),
]
tex = [
    r"\begin{table}[t]",
    r"\centering\small",
    r"\begin{tabular}{lrrrl}\toprule",
    r"Release & Local grouped BA & Public BA & Submission & Note\\\midrule",
]
for row in rows:
    tex.append(" & ".join(row) + r"\\")
tex += [
    r"\bottomrule\end{tabular}",
    r"\caption{Project history through V7. Internal grouped balanced accuracy and hidden Kaggle public scores are distinct evaluation sources. V7 local OOF is unavailable; the UltraBERT 0.897 diagnostic is omitted because its checkpoint fold lineage was contradicted.}",
    r"\label{tab:publicscores}",
    r"\end{table}",
]
(OUT / "public_scores.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
