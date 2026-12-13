# Build the paper PDF. Regenerate tables/figures first with:
#   uv run python scripts/paper_examples.py && uv run python scripts/make_paper_artifacts.py
# (CPU only). Requires TeX Live with latexmk, natbib, tcolorbox.
.PHONY: all clean
all: main.pdf
main.pdf: main.tex checklist.tex references.bib neurips_2026.sty $(wildcard tables/*.tex) $(wildcard figures/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
clean:
	latexmk -C main.tex
