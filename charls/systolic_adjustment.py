"""Aggregate eligibility after a prespecified systolic adjustment."""
import numpy as np

from .panel import full_eligibility


AGE_CUTOFFS = [55,65,75]
SBP_SHIFT = np.array([5.32,6.56,6.57,3.94])


def classify(frame):
    out = frame.copy()
    out["htn"] = (out.sbp.ge(140) | out.dbp.ge(90) | out.antiht.eq(1)).astype(int)
    out["eligible"] = full_eligibility(out.sbp,out.dbp,out.antiht,out.heart,out.stroke,out.diabetes)
    return out
