"""Read the aggregate literature and author-estimated model constants."""
import pandas as pd

from paths import INPUTS

CONSTANTS = pd.read_csv(INPUTS / "external_inputs_literature.csv").set_index("id", verify_integrity=True)
STROKE_PR = float(CONSTANTS.at["stroke_pr", "value"])
STROKE_PR_MISCLASSIFICATION_ADJUSTED = float(CONSTANTS.at["stroke_pr_adjusted", "value"])
STROKE_PR_LOG_SD = float(CONSTANTS.at["stroke_pr_log_sd", "value"])
