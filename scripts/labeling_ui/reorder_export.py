"""Derive a reorder-only copy of a completed export so it matches its frozen sheet's row order.

  uv run python scripts/labeling_ui/reorder_export.py <olmo|qwen|qwen_gap> <A|C> in.csv out.csv

Used once for the Qwen gap A export, which arrived in sheet C's row order (deviation recorded in
artifacts/labeling/selection_gap_human_qwen_v1/incoming/DEVIATION_A_row_order.md). Rows are
matched by unique sample_id; every column of every row is asserted unchanged. Never edits in place.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import server as ui
from verify_export import ALL_SHEETS


def main() -> None:
    if len(sys.argv) != 5 or (sys.argv[1], sys.argv[2]) not in ALL_SHEETS:
        raise SystemExit(__doc__)
    src, out = Path(sys.argv[3]), Path(sys.argv[4])
    if out.exists() or out.resolve() == src.resolve():
        raise SystemExit(f"refusing to overwrite {out}")
    frozen = ui.read_sheet(ALL_SHEETS[(sys.argv[1], sys.argv[2])])
    with src.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    by_id = {r["sample_id"]: r for r in rows}
    assert len(by_id) == len(rows) == len(frozen), "duplicate or missing sample_ids"
    assert set(by_id) == {r["sample_id"] for r in frozen}, "sample_id sets differ"
    for fr in frozen:
        for col in ("statement", "response"):
            assert by_id[fr["sample_id"]][col] == fr[col], f"{fr['sample_id']}: {col} differs"
    reordered = [by_id[fr["sample_id"]] for fr in frozen]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(reordered)
    # self-check: same multiset of complete rows, only order changed
    with out.open(newline="", encoding="utf-8") as f:
        back = list(csv.DictReader(f))
    assert sorted(map(tuple, (r.values() for r in back))) == sorted(map(tuple, (r.values() for r in rows)))
    print(f"wrote {out} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
