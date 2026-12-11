# LLMPrint research paper

This is a venue-neutral, living research manuscript for the LLMPrint project. Draft identifier: `v0.1-v7-research-draft`. It reports work through the V7 Qwen submission and does not represent a venue submission or acceptance.

## Build the evidence-derived assets

From the repository root, with Python, pandas, and matplotlib installed:

```powershell
python researchpaper/scripts/generate_tables.py
python researchpaper/scripts/generate_figures.py
python researchpaper/scripts/verify_manuscript.py
```

To compile, install a TeX distribution that provides `latexmk`, `pdflatex`, TikZ, `natbib`, and the packages listed in `main.tex`, then run:

```powershell
cd researchpaper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The expected PDF path is `researchpaper/build/LLMPrint_Research_Paper.pdf`. `latexmkrc` sets the output directory to `build/`. Compilation is only marked successful when the actual PDF is present and the verification script records its metadata.

## Evidence policy

`metadata/evidence_registry.csv` traces quantitative claims to source files, commit IDs, evaluation protocol, and status. `metadata/claims_registry.csv` tracks manuscript statements and their qualifications. Leaderboard scores, internal validation, conditional likelihood accuracy, and upstream author-reported results are separate evidence categories. Missing estimates remain missing; do not infer them from plots or narrative summaries.

## Updating for V8+

1. Add each new run to `metadata/experiment_registry.csv` with data/split/checkpoint identity and leakage status.
2. Add quantitative evidence rows and supporting claim IDs before modifying the results prose.
3. Add source records and license/provenance status for new artifacts.
4. Update the source-backed table/figure generator, regenerate outputs, and update `paper_manifest.json` with the new checkpoint and commit.
5. Preserve prior draft snapshots in version control; do not overwrite reported historical scores.
6. Revisit the abstract and conclusion only after the evidence qualifies a changed summary.

The manuscript must not be publicly distributed, posted to arXiv, or submitted to a venue without separate author authorization.
