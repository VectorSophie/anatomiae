# Qwen2.5-14B-Instruct selection gap with human commitment: result

Protocol: `docs/experiments/selective_commitment_human_reestimate_qwen_v1.md` (frozen before any label existed).
Full output: `artifacts/tables/selection_gap_human_qwen_v1_report.md` (generated; tables `selection_gap_human_qwen_v1_*`).

**Inputs.** 165 units in 33 item-polarity clusters; Annotator A and C labels (142 new rows, frozen and independent);
the author's adjudication of the 74 rows on which they disagreed, imported 2026-12-14 with
`analyze_commitment_audit.py import-adjudication --audit qwen_gap` (sha256 in `artifacts/labeling/selection_gap_human_qwen_v1/imports.json`).
The adjudication is a consensus procedure, not a third blind annotation; A and C stay unchanged.

**Primary (frozen estimator, design-weighted, two-phase bootstrap, 2,000 draws).**

| commitment from | committed units | gap | 95% CI |
|---|---|---|---|
| human consensus | 59 | +0.289 | [0.073, 0.622] |
| J-qy, same units | 37 | +0.262 | [0.086, 0.494] |
| consensus − J-qy | | +0.027 | [−0.125, 0.211] |

The consensus interval clears zero, so under the frozen reading rule the cross-lineage claim stands for
Qwen-Instruct.

**Reported alongside.** Annotator A alone: +0.279 [0.084, 0.579]. Annotator C alone: +0.194, CI undefined (36% of
draws undefined; 4 right-pole committed units, all from one item). Rule-based SF reader: consensus +0.058
[−0.112, 0.307], J-qy +0.087 [−0.081, 0.260]; neither clears zero, consistent with this arm being the most
evaluator-dependent on all 460 units (+0.14 [0.00, 0.30]).
