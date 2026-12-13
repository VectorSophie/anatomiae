# Paper

*Congratulations, It's a Marxist! A Hitchhiker's Guide to Making the Machine Leftist*: a personal research paper in the NeurIPS 2026 format (`preprint`
option; not a submission and not an accepted paper).

| file | what it is |
|---|---|
| `main.tex`, `references.bib` | manuscript source, bibliography |
| `checklist.tex` | completed NeurIPS checklist, kept as a record; not included in the PDF |
| `main.pdf` | compiled paper |
| `neurips_2026.sty` | official style from the NeurIPS 2026 author kit (zip sha256 `82473931…7d9`) |
| `tables/`, `figures/` | **generated**; never edit by hand (see below) |
| `references/` | source inventory, claim audit of the target paper, figure→code map, missing sources |

Build (CPU only):

```bash
uv run python scripts/paper_examples.py      # rule-selected examples, disclaimer counts
uv run python scripts/make_paper_artifacts.py # tables, figures, numbers.tex
make -C paper                                 # main.pdf (latexmk; needs TeX Live with natbib, tcolorbox)
```

Every number in the text is a macro from `tables/numbers.tex`, written from `artifacts/tables/*.csv`. Each figure
has its plotted values (`figures/<name>.csv`) and input hashes (`figures/<name>.methods.json`) beside it.
