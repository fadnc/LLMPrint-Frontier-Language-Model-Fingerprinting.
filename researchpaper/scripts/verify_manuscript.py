"""Validate manuscript citations, evidence registries, and generated assets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from datetime import date
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    errors: list[str] = []
    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    section_files = list((PAPER / "sections").glob("*.tex")) + list((PAPER / "appendix").glob("*.tex"))
    tex = main_tex + "\n" + "\n".join(p.read_text(encoding="utf-8") for p in section_files)
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    bibkeys = set(re.findall(r"@\w+\s*\{\s*([^,]+)", bib))
    citekeys = {key.strip() for group in re.findall(r"\\cite\w*\{([^}]+)\}", tex) for key in group.split(",")}
    for key in sorted(citekeys - bibkeys):
        errors.append(f"Missing BibTeX key: {key}")

    inputs = re.findall(r"\\(?:input|include)\{([^}]+)\}", main_tex)
    for input_name in inputs:
        if not (PAPER / f"{input_name}.tex").exists():
            errors.append(f"Missing TeX input: {input_name}.tex")

    claims = read_csv(PAPER / "metadata" / "claims_registry.csv")
    evidence = read_csv(PAPER / "metadata" / "evidence_registry.csv")
    citations = read_csv(PAPER / "metadata" / "citation_registry.csv")
    evidence_ids = {row["evidence_id"] for row in evidence}
    citation_ids = {row["citation_key"] for row in citations}
    for key in sorted(citekeys - citation_ids):
        errors.append(f"Citation missing from citation registry: {key}")
    for row in claims:
        for evidence_id in row["evidence_ids"].split(";"):
            if evidence_id not in evidence_ids and evidence_id != "artifact audit":
                errors.append(f"Claim {row['claim_id']} references absent evidence {evidence_id}")

    assets = [
        PAPER / "tables" / "generated" / "public_scores.tex",
        PAPER / "tables" / "generated" / "historical_release_data.csv",
        PAPER / "figures" / "generated" / "public_progression.pdf",
        PAPER / "figures" / "generated" / "class_distribution.pdf",
        PAPER / "figures" / "generated" / "passage_length.pdf",
        PAPER / "figures" / "generated" / "external_screening_funnel.pdf",
        PAPER / "figures" / "generated" / "batch_sensitivity.pdf",
        PAPER / "figures" / "generated" / "validation_public_comparison.pdf",
        PAPER / "figures" / "generated" / "v5_confusion_matrix.pdf",
        PAPER / "figures" / "generated" / "likelihood_ablation.pdf",
        PAPER / "figures" / "generated" / "provider_vs_model.pdf",
    ]
    for asset in assets:
        if not asset.exists() or asset.stat().st_size == 0:
            errors.append(f"Missing/empty generated asset: {asset.relative_to(PAPER)}")

    for graphic in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex):
        target = PAPER / "figures" / "generated" / graphic
        if not target.exists():
            errors.append(f"Missing referenced figure: {graphic}")

    for source in re.findall(r"\\input\{([^}]+)\}", tex):
        target = PAPER / source
        if not target.exists() and not target.with_suffix(".tex").exists():
            errors.append(f"Missing referenced TeX source: {source}")

    required_sections = [
        "00_abstract.tex", "01_introduction.tex", "02_related_work.tex",
        "03_problem_formulation.tex", "04_dataset.tex", "05_methodology.tex",
        "06_experimental_setup.tex", "07_results.tex", "08_ablation_studies.tex",
        "09_generalization.tex", "10_discussion.tex", "11_limitations.tex",
        "12_ethics.tex", "13_conclusion.tex",
    ]
    for name in required_sections:
        if not (PAPER / "sections" / name).exists():
            errors.append(f"Missing required section: {name}")

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    figure_hashes = {p.name: sha256(p) for p in sorted((PAPER / "figures" / "generated").glob("*.pdf"))}
    table_hashes = {p.name: sha256(p) for p in sorted((PAPER / "tables" / "generated").iterdir()) if p.is_file()}
    manifest_path = PAPER / "metadata" / "paper_manifest.json"
    manifest = {
        "manuscript_version": "v0.1-v7-research-draft",
        "research_checkpoint": "V7 Qwen production release",
        "evidence_base_commit": "3ba4dfe",
        "manifest_generation_commit": commit,
        "generation_date": date.today().isoformat(),
        "included_experiments": [row["experiment_id"] for row in read_csv(PAPER / "metadata" / "experiment_registry.csv")],
        "figure_sha256": figure_hashes,
        "table_sha256": table_hashes,
        "pdf_path": "build/LLMPrint_Research_Paper.pdf",
        "compilation_status": "NOT_COMPILED",
        "compiler": "not found in initial environment inspection",
        "verification_errors": errors,
    }
    pdf = PAPER / "build" / "LLMPrint_Research_Paper.pdf"
    if pdf.exists() and pdf.stat().st_size > 0:
        manifest["compilation_status"] = "PDF_PRESENT_REQUIRES_REVIEW"
        manifest["pdf_bytes"] = pdf.stat().st_size
        manifest["pdf_sha256"] = sha256(pdf)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if errors:
        print("Manuscript verification failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"Verified {len(required_sections)} sections, {len(citekeys)} citations, {len(claims)} claims, and {len(assets)} required generated assets.")
    print(f"PDF status: {manifest['compilation_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
