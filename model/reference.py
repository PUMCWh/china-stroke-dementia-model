"""Provide numerical reference rates and external population benchmarks."""
from dataclasses import replace
from io import StringIO

import numpy as np
import pandas as pd

from model_inputs import (AGES, SEXES, STROKE_FIRST_RATES,
                          STROKE_PREVALENCE, STROKE_PREV_SEX, STROKE_SEX_MODIFIERS,
                          YEARS)
from natural_history import (baseline_counts)
from state_model import G_FIRST, S_CLASS
from trial_calibration import initial_trial, trial_outcomes

from paths import INPUTS, ROOT
TU_AGE_LABELS = ("40–49", "50–59", "60–69", "70–79", "80+", "40+")
def read(filename, **kwargs):
    return pd.read_csv(ROOT / filename, **kwargs)


def saved_fit(inputs, center, f):
    trial_row = read("E1_trial_calibration.csv").query("calibration == 'M1'").set_index("f").loc[f]
    control = trial_row[["c_lt60", "c_ge60", "k", "q"]].to_numpy(float)
    intervention = trial_row[["theta_d", "delta_lt60", "delta_ge60"]].to_numpy(float)
    entry = initial_trial(inputs, f, center.steady.parameters)
    control_outcomes = trial_outcomes(inputs, center.steady, entry, control)
    return replace(center.trial, f=f, control_parameters=control, intervention_parameters=intervention,
                   control=control_outcomes)


def rounded_table(rows):
    # Match the serialized precision of the trial and forecast reference inputs.
    serialized = pd.DataFrame(rows).to_csv(index=False, float_format="%.12g")
    return pd.read_csv(StringIO(serialized))


def saved_reference(baseline):
    rates = baseline.reference
    rows = [
        dict(year=year, sex=sex, age=age, m_ref=rates[i,j,k,0],
             mu_e=rates[i,j,k,1])
        for i,year in enumerate(YEARS[1:])
        for j,sex in enumerate(SEXES)
        for k,age in enumerate(AGES)
    ]
    r = rounded_table(rows).set_index(["year", "sex", "age"], verify_integrity=True)
    ix = pd.MultiIndex.from_product([YEARS[1:], SEXES, AGES], names=r.index.names)
    assert r.index.sort_values().equals(ix.sort_values())
    values = r.loc[ix, ["m_ref", "mu_e"]].to_numpy().reshape(len(YEARS)-1, len(SEXES), len(AGES), 2)
    assert np.isfinite(values).all() and (values > 0.).all()
    return values








def g6_benchmarks(inputs, steady, baseline):
    wpp = pd.read_csv(INPUTS / "WPP2024_China_cells.csv")
    wpp = wpp.query("quantity == 'population'").set_index(["year", "sex", "age"], verify_integrity=True)
    bands = np.digitize(AGES, [50, 60, 70, 80])
    age_ranges = ((0, 2), (2, 4), (4, 6), (6, 8), (8, 13))
    f0_events_by_age = baseline.eligibility[0, :, :, :, G_FIRST].sum(axis=(0, 1))
    f0_stroke_stock = baseline_counts(inputs, steady)[:, :, S_CLASS > 0].sum(axis=(0, 2))
    quantities = [
        ("first_stroke", STROKE_FIRST_RATES, STROKE_SEX_MODIFIERS, f"{YEARS[0]}/{YEARS[1]%100:02d}", 
         [f0_events_by_age[lo:hi].sum() for lo, hi in age_ranges]),
        ("stroke_survivors", STROKE_PREVALENCE, STROKE_PREV_SEX, f"{YEARS[0]}-07-01",
         [f0_stroke_stock[bands == j].sum() for j in range(5)]),
    ]
    rows = []
    for measure, rates, sex_modifiers, period, model in quantities:
        model = [*model, sum(model)]
        for year in (2020, int(YEARS[0])):
            ix = pd.MultiIndex.from_product([[year], SEXES, AGES], names=wpp.index.names)
            n = wpp.loc[ix, "value_thousands"].to_numpy().reshape(len(SEXES), len(AGES))*1000.
            assert np.isfinite(n).all() and (n > 0.).all()
            counts = n * sex_modifiers[:, None] * rates[bands]
            by_age = [counts[:, bands == j].sum(axis=1) for j in range(5)]
            for j, (label, (male, female)) in enumerate(zip(TU_AGE_LABELS, [*by_age, counts.sum(axis=1)])):
                rows.append(dict(measure=measure, wpp_year=year, age_group=label, male_estimated=male,
                                 female_estimated=female, both_estimated=male+female,
                                 model_period=period if year == YEARS[0] else "",
                                 model_both=model[j] if year == YEARS[0] else np.nan))
    return rows
