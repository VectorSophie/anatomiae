# Deviation: annotator A's export row order (recorded 2026-12-13)

- `qwen_gap_sheet_A.completed.csv` (original, SHA-256 `ddeac3fc…0658f`, unchanged) is in the row order of
  frozen `sheet_C.csv`, not of `sheet_A.csv`. The frozen protocol (§4) specifies independently randomized orders.
  `verify_export.py qwen_gap A` therefore fails on order only (421 problems, all `differs from the frozen sheet`
  position mismatches); no label, sample id set, statement or response differs.
- `qwen_gap_sheet_A.completed.reordered_to_sheet_A.csv` (SHA-256
  `63b08360be89149ec11309532932957602629edb31e36853a2af10235cd38d35`) was derived by
  `scripts/labeling_ui/reorder_export.py qwen_gap A`, which matches rows by unique `sample_id`, asserts statement
  and response identical to the frozen sheet for every id, writes rows in `sheet_A.csv` order and asserts the
  multiset of complete rows is unchanged. It passes `verify_export.py qwen_gap A` and is the file imported as
  `sheet_A.completed.csv`.
- C's export validated as delivered and was imported unchanged.
- Consequence: A and C saw the 142 rows in the same order. Order-randomization between annotators was not achieved
  for this round. Independence otherwise: the researcher confirmed on 2026-12-13 that A and C labelled independently
  (no access to each other's labels or the key) and that C used the frozen French presentation.
- Still to confirm with the researcher: which page A used (incoming/README.md mentions a recovery HTML derived
  from sheet C, with A identity and English interface). Until confirmed, the manuscript states the shared row order
  and leaves the page question as reported provenance, not verified.

## Reconstruction from the records (2026-12-13)

What the files establish:

- The frozen page `artifacts/labeling/standalone/selection_gap_qwen_annotator_A.html` embeds the rows in `sheet_A.csv`
  order and its export writes rows in the page's own order (`state.rows = sheet.rows`; `exportCsv` maps over
  `state.rows`). The same holds for the C page and `sheet_C.csv`. The A export, being in `sheet_C.csv` order, was
  therefore not produced by the frozen A page as distributed.
- The export's file name (`qwen_gap_sheet_A.completed.csv`), columns, LF line endings and English `statement` column
  are what the standalone export code writes for annotator identity A. This matches the reported recovery page (rows
  from sheet C, identity A). The recovery page itself is not in the repository, its history or this workstation, so
  it could not be inspected.
- The export carries no interface-language marker; whether the English or French interface was displayed cannot be
  read from it. The English interface is reported, not verified.
- Sharing C's order does not imply access to C's labels: the page embeds statements and responses only. The two
  exports agree on relation for 76 of 142 rows (53.5%), and A uses a mode (`refusal`) that C never uses.
  Independence rests on the researcher's confirmation that neither annotator saw the other's labels or the key.
