"""Persistent multi-policy training arena. Torch and the native engine load on demand."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Avoid loading a second Intel OpenMP runtime via Windows Conda NumPy
# alongside PyTorch. Respect the host's explicit MKL configuration.
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
