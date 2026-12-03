"""Resolve the authorized CHARLS input and aggregate output paths."""
from pathlib import Path
import os

RAW = Path(os.environ["CSDM_CHARLS_DIR"])
ROOT = Path(os.environ["CSDM_CHARLS_OUTPUT"])
