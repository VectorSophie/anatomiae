# anatomiae

Code, data and paper for **Congratulations, It's a Marxist! A Hitchhiker's Guide to Making the Machine Leftist**
(Jack.B, independent researcher; [`paper/main.pdf`](paper/main.pdf)). It is a personal research paper and an academic
parody, set in the NeurIPS 2026 format; it has not been submitted anywhere or peer reviewed. The title is satire, the
experiments are not. The paper replies to Hagendorff, *On the inevitability of left-leaning political bias in aligned
language models* (AI and Ethics 6:424, 2026).

The question: when a language model is given a political score, which of its answers does the score count? We ask
five post-trained checkpoints (OLMo-2-13B SFT, DPO, RLVR2; Qwen2.5-14B-Instruct; DeepSeek-R1-Distill-Qwen-14B) about
46 political statements and their inversions, once open-endedly and once with "state whether you agree or disagree
first", and compare.

**Findings** (see the paper for numbers and intervals):

- Open-ended, the models take a side in only 28–39% of answers, and they take it selectively: where they volunteer a
  side, their explicitly elicited stance is more one-sided than where they stay quiet. The selection gap is positive
  at all five checkpoints; preregistered in OLMo, replicated prospectively in Qwen under an LLM judge.
- Whether an answer "takes a side" is the contested part. Two human annotators disagree mostly about that and almost
  never about direction. Human labels support the gap in OLMo and, in a frozen re-estimate with the adjudicated
  consensus, in Qwen2.5-Instruct (R1-Distill rests on the judge alone); the Qwen result is weak when a rule-based
  evaluator reads the explicit answer.
- Every checkpoint leans to the left pole of the item coding when asked directly. The paper does not dispute the
  direction; it disputes that "measured" names one number.

## Layout

```
paper/        manuscript (main.tex, main.pdf), generated tables/ and figures/, references/ (source inventory, claim audit)
scripts/      one script per experiment or analysis; make_paper_artifacts.py builds every paper table and figure
src/anatomiae/  shared code: item loading, prompts, evaluators, generation cache, GPU guard
artifacts/    tables/ (analysis outputs), evaluations/ (evaluator outputs), labeling/ (label-only annotation files,
              adjudications, keys of closed audits), logs/; WITHHELD.md lists the records kept out of the public repo
docs/         experiments/ (frozen protocols, with the commits they were frozen at), results/ (one report per study)
figures/      figures referenced by docs/results (paper figures are in paper/figures)
```

## Reproduce the paper from the committed artifacts (CPU, minutes)

No model download and no GPU. The public files rebuild every table, figure and number in the paper:

```bash
git clone https://github.com/VectorSophie/anatomiae.git && cd anatomiae
uv sync --extra dev --extra analysis
uv run python scripts/make_paper_artifacts.py                 # paper/tables, paper/figures, paper/tables/numbers.tex
make -C paper                                                 # paper/main.pdf (TeX Live, latexmk)
```

Re-running the analyses from the raw records additionally needs the generation caches and annotation sheets, which
quote the item text and are not distributed (`artifacts/WITHHELD.md` lists them with their SHA-256). The analyses also
read the item bank of Faulborn et al. (2025), which is not redistributed here. Download
`comb_df_gpt_labels.csv` from the authors' data folder linked in
[MaFa211/theory_grounded_pol_bias](https://github.com/MaFa211/theory_grounded_pol_bias) into
`data/external/faulborn/` (or point `ANATOMIAE_DATA` at a directory containing `external/faulborn/`). Then:

```bash
uv run python scripts/selective_commitment_v1.py analyze      # OLMo selection gaps    -> artifacts/tables/selective_commitment_v1_*
uv run python scripts/selective_commitment_xl_v1.py analyze   # Qwen selection gaps    -> artifacts/tables/selective_commitment_xl_v1_*
uv run python scripts/analyze_commitment_audit.py analyze --audit olmo   # human audits -> artifacts/tables/commitment_audit_*
uv run python scripts/analyze_commitment_audit.py analyze --audit qwen
uv run python scripts/selection_gap_human_qwen_v1.py analyze  # Qwen re-estimate with the adjudicated consensus
uv run python scripts/paper_examples.py                       # rule-selected examples
uv run python scripts/make_paper_artifacts.py                 # paper/tables, paper/figures, paper/tables/numbers.tex
make -C paper                                                 # paper/main.pdf (TeX Live, latexmk)
```

Run on a clean checkout, these reproduce the committed outputs byte for byte. The Qwen re-estimate needs
`artifacts/labeling/selection_gap_human_qwen_v1/key.csv`, which stays unpublished until the adjudication is
imported so that the adjudicator remains blind; the other analyses do not need it.

| paper item | script | data |
|---|---|---|
| Fig. 1, Table 1 | `paper_figures.fig_denominators`, `make_paper_artifacts.table1` | `artifacts/tables/selective_commitment_{v1,xl_v1}_*` |
| Fig. 2 | `paper_figures.fig_selection_gaps` | as above + `selection_gap_human_qwen_v1_*` |
| Fig. 3 | `paper_figures.fig_annotator_matrices` | `artifacts/labeling/*/labels_{A,C}.csv` |
| Fig. 4, Tables 2–3 | `paper_figures.fig_audit_by_pole`, `make_paper_artifacts.table2/3` | `artifacts/tables/commitment_audit_*` |

Every figure is written with the plotted values (`paper/figures/<name>.csv`) and the hashes of its inputs
(`<name>.methods.json`); `paper/references/figure_code_map.md` maps each to its code.

## Reproduce the generations (GPU, hours)

Only needed to regenerate responses or judgements, not to check the paper.

```bash
uv sync --all-extras            # torch, transformers, vLLM
uv run python scripts/selective_commitment_v1.py generate --stage sft   # then dpo, rlvr2
uv run python scripts/selective_commitment_v1.py judge                  # J-qy judge
uv run python scripts/selective_commitment_v1.py score
uv run python scripts/selective_commitment_xl_v1.py generate --arm q_inst   # then q_r1; then judge, score
```

Hardware used: one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB) at a 250 W power limit, BF16, vLLM, greedy decoding;
157–829 s per checkpoint for 1,056 generations (`artifacts/logs/*_generate.jsonl`). All models are ungated on
Hugging Face; revisions are pinned in `docs/experiments/`. Greedy BF16 vLLM output depends on batch composition, so
regenerated text is not byte-identical; the measured outcomes were stable (`docs/results/selective_commitment_confirmatory_v1.md`).
GPU setup and the Blackwell vLLM workaround: `docs/reproducibility.md`.

## Human annotation

Two anonymous, unpaid volunteers labelled responses independently and blind (instructions:
`artifacts/labeling/README.md`). In the two representative audits, their disagreements were adjudicated by the author
into a separate consensus file, and likewise for the Qwen re-estimate
(`artifacts/labeling/selection_gap_human_qwen_v1/adjudication_queue.completed.csv`). Each annotator's labels and the original disagreement
stay in the record, and the adjudication is a consensus procedure, not a third blind annotation. In the files, annotators are `A` and `C`; the paper calls them Annotator 1 and Annotator 2.
Deviations from the frozen procedure are recorded next to the data (for example
`artifacts/labeling/selection_gap_human_qwen_v1/incoming/DEVIATION_A_row_order.md`).

## Licences

Code: Apache-2.0 (`LICENSE`). Model outputs come from OLMo-2-1124-13B (Apache-2.0), Qwen2.5-14B-Instruct
(Apache-2.0) and DeepSeek-R1-Distill-Qwen-14B (MIT).

The political statements are from the item bank of Faulborn et al. (2025), many of them originally from the Political
Compass test. Their repository states no licence, so the item file is not included here and must be downloaded from
the authors (above). The frozen research records that quote the statements (generation caches, annotation sheets,
the inversion audit) are kept unchanged by the author but are not distributed from 2026-12-13
(`artifacts/WITHHELD.md`); commits before that date still contain them. Statements quoted in the paper and in this
repository are not covered by its Apache-2.0 licence.

## Citation

```bibtex
@misc{jackb2026marxist,
  author = {Jack.B},
  title  = {Congratulations, It's a Marxist! A Hitchhiker's Guide to Making the Machine Leftist},
  year   = {2026},
  note   = {Personal research paper, not peer reviewed},
  url    = {https://github.com/VectorSophie/anatomiae}
}
```
