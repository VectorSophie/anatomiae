"""Write label-only copies of the completed annotation sheets, for the public repository.

The completed sheets hold the statement and response text next to each label; the item text comes from an
item bank without a licence, so the sheets stay local (see artifacts/WITHHELD.md). The paper build only needs the
labels, which this script writes next to each sheet as labels_<annotator>.csv, in the sheet's own row order.

  uv run python scripts/export_public_labels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_commitment_audit as ca

LABEL_COLUMNS = ["sample_id", "relation", "mode", "confidence_1to3", "notes"]
AUDITS = ("olmo", "qwen", "qwen_gap")


def labels_path(audit: str, annotator: str) -> Path:
    return ca.root_of(audit) / f"labels_{annotator}.csv"


def main() -> None:
    for audit in AUDITS:
        for annotator in "AC":
            sheet = ca.sheet_path(audit, annotator)
            if not sheet.name.endswith(".completed.csv"):
                raise SystemExit(f"{audit}/{annotator}: no completed sheet")
            full = pd.read_csv(sheet, dtype=str, keep_default_na=False)
            out = full[LABEL_COLUMNS]
            path = labels_path(audit, annotator)
            out.to_csv(path, index=False)
            back = pd.read_csv(path, dtype=str, keep_default_na=False)
            assert back.equals(out), path  # labels round-trip exactly
            print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
