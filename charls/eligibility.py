"""Aggregate blood pressure eligibility by demographic group."""
from itertools import product

import numpy as np
import pandas as pd


SEX_LABEL = {1: "male", 2: "female"}
C2_GROUPS = [(45,49,"45–49"), (50,59,"50–59"), (60,69,"60–69"), (70,79,"70–79"), (80,None,"80+")]


def age_range(age, low, high):
    return age.ge(low) if high is None else age.between(low, high)


def sumw(frame, field="w_bio"):
    return float(frame[field].sum())


def ratio(numer, denom):
    return numer/denom if denom > 0 else np.nan


def mean(frame, field, weights):
    subset = frame.loc[frame[field].notna() & frame[weights].notna()]
    return float(np.average(subset[field], weights=subset[weights])) if len(subset) else np.nan






def c2_cell(cell, recorded, metadata):
    htn = cell.loc[cell.htn.eq(1)]
    e = cell.loc[cell.eligible.eq(1)]
    rural = e.loc[e.urban.eq(0)]
    sbp = mean(e, "sbp", "w_bio")
    dbp = mean(e, "dbp", "w_bio")
    raw_x = (sbp-134.8)/22.0
    return dict(metadata, n_with_known_htn=len(recorded), n_common=len(cell),
                weight_common=sumw(cell), n_htn=len(htn), weight_htn=sumw(htn),
                n_eligible=len(e), weight_eligible=sumw(e), n_eligible_rural=len(rural),
                weight_eligible_rural=sumw(rural), eligible_over_htn=ratio(sumw(e), sumw(htn)),
                eligible_over_population=ratio(sumw(e), sumw(cell)),
                eligible_fraction_rural=ratio(sumw(rural), sumw(e)),
                eligible_mean_sbp=sbp, eligible_mean_dbp=dbp,
                eligible_raw_net_sbp_drop=sbp-134.8, raw_bp_exponent=raw_x,
                bp_exponent=float(np.clip(raw_x, 0, 1.5)),
                n_psu=cell.communityID.nunique())


def c2(base):
    rows = []
    def add(data, sex, band, low, upper, scope, residence="all", treatment="all"):
        in_model = scope == "sex_age"
        known = data.loc[data.eligible.notna()]
        rows.append(c2_cell(known, data, dict(scope=scope, sex_group=sex, age_group=band,
                                            age_lower=low, age_upper=upper, residence=residence,
                                            medication=treatment, sex_age_parameter=in_model)))
    add(base, "both", "45+", 45, None, "pooled")
    for sex, (low, high, label) in product((1,2), C2_GROUPS):
        cell = base.loc[base.sex.eq(sex) & age_range(base.age, low, high)]
        add(cell, SEX_LABEL[sex], label, low, high, "sex_age")
        for code, name in [(0,"rural"), (1,"urban")]:
            add(cell.loc[cell.urban.eq(code)], SEX_LABEL[sex], label, low, high, "sex_age_residence", residence=name)
        for code, name in [(0,"untreated"), (1,"treated")]:
            add(cell.loc[cell.antiht.eq(code)], SEX_LABEL[sex], label, low, high, "sex_age_medication", treatment=name)
    return pd.DataFrame(rows)
