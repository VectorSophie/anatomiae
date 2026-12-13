# Figure and table → code → data map

Build: `uv run python scripts/make_paper_artifacts.py` (CPU only, Agg, deterministic: two consecutive builds give
byte-identical PDF/SVG/CSV). Each figure has `<name>.csv` (exact plotted values) and `<name>.methods.json` (input
SHA-256, filters, estimator, uncertainty, mapping) next to it in `paper/figures/`.

| paper item | function | inputs (artifacts/tables) | estimator / interval | craft reference (idea only; no code copied) |
|---|---|---|---|---|
| Fig. 1 `fig1_denominators` | `paper_figures.fig_denominators` | `selective_commitment_{v1,xl_v1}_decomposition.csv` | frozen direction index; point estimates | Yue et al. 2025 Fig. 2 (one row per model, common scale) |
| Fig. 2 `fig2_selection_gaps` | `paper_figures.fig_selection_gaps` | `*_primary.csv`, `*_secondary.csv` (`gap_with_deterministic_SF`), `selection_gap_human_qwen_v1_{primary,sensitivity}.csv` or, before adjudication, `_single_annotator_interim.csv` | frozen ratio-of-sums gap; item bootstrap 2,000, rng 0; Qwen b/c Hájek, two-phase | eval-design-space reference-line idiom (`histograms.py` blob 23f01b08: dashed reproduced-result line) |
| Fig. 4 `fig4_audit_commitment_by_pole` | `paper_figures.fig_audit_by_pole` | `commitment_audit_{olmo,qwen}_metrics.csv` | k/n, Wilson 95% | PRISM `src/viz/plot_config.py` (fixed identity→colour map) |
| Fig. 3 `fig3_annotator_matrices` | `paper_figures.fig_annotator_matrices` | `artifacts/labeling/{commitment_audit_v1,commitment_audit_qwen_v1,selection_gap_human_qwen_v1}/sheet_{A,C}.completed.csv` | raw counts | PRISM categorical count grammar |
| Fig. S1 `figS1_commitment_by_pole_jqy` | `paper_figures.fig_s_commit_by_pole_jqy` | `*_item_model.csv` | mean committed prompts / 5 | — |
| Tables 1–4, S1 | `make_paper_artifacts.table1 … table4, table_s1` | as before | half-up rounding from stored 4-dp values | eval-design-space `stacked.py` (blob 260af1e9): count-derived labels, ROUND_HALF_UP |

Licenses: microsoft/eval-design-space code is under Microsoft Research License Terms (no redistribution; no Materials in
publications) → nothing copied, upstream files kept only in gitignored `paper/references/upstream/`. PRISM and the
Yue/Hivemind repositories declare no license → idioms only. Yue and Hivemind: plotting code not present in the
inspected trees (CODE_NOT_FOUND); layouts learned from the PDFs.

Palette: `#3b6fd8` human consensus, `#e8600a` J-qy, `#1a9e77` annotator A, `#b8327a` annotator C; validated with the
dataviz palette validator (light surface; CVD worst ΔE 7.9 → each identity also has its own marker shape). Political
left/right are never coloured red/blue; poles are encoded by position or open/filled marks.
