"""Resolve model inputs, outputs and the selected natural history."""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("CSDM_INPUTS", PACKAGE / "inputs"))
CONFIG_NAME = os.environ.get("CSDM_HISTORY", "final_2026")
NATURAL_HISTORY = "fatality_30day" if CONFIG_NAME == "final_2026_fatality30" else "main"
BASE_YEAR = 2026
ROOT = Path(os.environ.get("CSDM_OUTPUT", PACKAGE / "results")) / CONFIG_NAME
SCRATCH = Path(os.environ.get("CSDM_SCRATCH", PACKAGE / "results" / ".cache"))
ANNUAL_OUTPUTS = {
    "F1_scenarios_yearly.csv", "P4_yearly_bands.csv", "P12_cumulative_by_year.csv",
    "K4_first_stroke_fatality.csv",
}
