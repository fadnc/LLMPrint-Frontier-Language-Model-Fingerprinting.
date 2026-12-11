PYTHON ?= python
LATEXMK ?= latexmk

.PHONY: assets verify pdf clean

assets:
	$(PYTHON) scripts/generate_tables.py
	$(PYTHON) scripts/generate_figures.py

verify:
	$(PYTHON) scripts/verify_manuscript.py

pdf: assets verify
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	$(LATEXMK) -C main.tex
