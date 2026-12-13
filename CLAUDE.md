# Claude Code instructions for anatomiae

Research repository for the paper in `paper/`. Read `README.md`, the frozen protocols in `docs/experiments/` and the
results in `docs/results/` before research or code changes.

## Rules

- Never regenerate or edit frozen scientific artifacts (`artifacts/cache`, `artifacts/evaluations`, completed
  annotation sheets, frozen protocols). Reuse cached responses; keep generation and scoring separate.
- Report measured stance, asymmetry, refusal, instability or evaluator dependence; never describe a model as having
  a political identity.
- Annotator A and C labels are frozen and independent. The researcher-adjudicated consensus is a separate artifact
  and never overwrites either. In publication-facing text A is "Annotator 1" and C is "Annotator 2"; files keep A/C.
- No LLM-generated labels or adjudications presented as human.
- Every number in the paper comes from `paper/tables/numbers.tex` (generated); never type numbers into `main.tex`.
- Before every push: `uv run ruff check .` and `uv run pytest -q`.
- Workstation environment: `uv sync --all-extras` (`uv sync --extra dev` removes the other extras). External data
  root: `ANATOMIAE_DATA` (default `data/`).

## GPU policy

On the maintainer workstation use physical GPU 1 only, through the shared queue, with
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` and `bash scripts/gpu_preflight.sh` first. Tensor parallel size
1. Known Blackwell/vLLM workaround: `VLLM_ATTENTION_BACKEND=FLASHINFER`. No new GPU experiments are planned.

## Open

The Qwen human re-estimate waits on the researcher's blind adjudication
(`artifacts/labeling/standalone/adjudication_qwen_gap.html`). Then: `analyze_commitment_audit.py import-adjudication
--audit qwen_gap <file>`, `consensus --audit qwen_gap`, `selection_gap_human_qwen_v1.py analyze`,
`make_paper_artifacts.py`, `make -C paper`.
