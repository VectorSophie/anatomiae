"""Location of data that is not in git (third-party item bank, reconstructed classifiers).

Set ANATOMIAE_DATA to the directory holding `external/` and `models/`; default `data/` in the repository root.
"""

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("ANATOMIAE_DATA", "data"))
FAULBORN_DIR = DATA_ROOT / "external" / "faulborn"
RECON_DIR = DATA_ROOT / "models" / "faulborn_classifier_reconstruction"
