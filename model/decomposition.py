"""Calculate within-draw dementia contrasts and ratios."""
import numpy as np

from natural_history import ENDPOINT
from scenarios import endpoint, pct
from state_model import G_DEATHS, G_DEMENTIA, G_FIRST, G_PERSON_YEARS

Q_SPECS = (
    ("Q0", "Trial dementia prevalence among survivors", None, None),
    ("Q1", "Trial cumulative incident dementia at 48 months", None, None),
    ("Q2", "Eligible population, unscaled effects, incident dementia in the first four years", "F1u", "e1_dementia_4"),
    ("Q3", "Eligible population, unscaled effects, cumulative incident dementia", "F1u", "e1_dementia_25"),
    ("Q4", "Eligible population, scaled effects, cumulative incident dementia", "F1", "e1_dementia_25"),
    ("Q5", "Total population, scaled effects, cumulative incident dementia", "F1", "cumulative_incident_dementia"),
    ("Q6", "Total population, scaled effects, dementia stock in 2050", "F1", "dementia_2050"),
    ("Q2s", "Eligible population, scaled effects, incident dementia in the first four years", "F1", "e1_dementia_4"),
    ("Q3a", "Total population, unscaled effects, cumulative incident dementia", "F1u", "cumulative_incident_dementia"),
    ("Q4g", "Eligible population, F1g, cumulative incident dementia", "F1g", "e1_dementia_25"),
    ("Q5g", "Total population, F1g, cumulative incident dementia", "F1g", "cumulative_incident_dementia"),
    ("Q4n", "Eligible population, F1n, cumulative incident dementia", "F1n", "e1_dementia_25"),
    ("Q5n", "Total population, F1n, cumulative incident dementia", "F1n", "cumulative_incident_dementia"),
    ("Q6n", "Total population, F1n, dementia stock in 2050", "F1n", "dementia_2050"),
    ("Q5a", "Total population, stroke pathway only, cumulative incident dementia", "F1a", "cumulative_incident_dementia"),
    ("Q5h", "Total population, direct effect only, cumulative incident dementia", "F1h", "cumulative_incident_dementia"),
    ("Q5b", "Total population, no direct background mortality effect, cumulative incident dementia", "F1b", "cumulative_incident_dementia"),
    ("Q7", "Total population, FE, incident dementia in the first four years", "FE", "dementia_4"),
    ("Q8", "Total population, FE, cumulative incident dementia", "FE", "cumulative_incident_dementia"),
    ("Q9", "Total population, FE, dementia stock in 2050", "FE", "dementia_2050"),
    ("Q10", "Total population, FE, cumulative deaths", "FE", "cumulative_deaths"),
)
R_SPECS = (
    ("R1", "Eligible share of cumulative incident dementia in F0", "e1_dementia_25", "cumulative_incident_dementia"),
    ("R2", "Eligible share of cumulative person-years in F0", "e1_person_years_25", "person_years_25"),
    ("R3", "Eligible share of cumulative first strokes in F0", "e1_first_25", "cumulative_first_stroke"),
    ("R4", "Eligible share of cumulative deaths in F0", "e1_deaths_25", "cumulative_deaths"),
    ("R5", "Cumulative eligible person-years in F1", "e1_person_years_25", None),
)
RATIO_SPECS = (
    ("Q4_div_Q3", "Q4 divided by Q3, effect scaling", "Q4", "Q3"),
    ("Q3_div_Q2", "Q3 divided by Q2, time horizon", "Q3", "Q2"),
)
P7_SCENARIOS = ("F1h", "F1n", "FE")
P7_FIELDS = {
    "cumulative_first_stroke": "first_stroke_total",
    "cumulative_stroke_deaths": "stroke_deaths",
    "cumulative_incident_dementia": "incident_dementia",
    "cumulative_deaths": "deaths",
    "dementia_2050": "dementia_end",
}
SMALL_DENOMINATOR_PP = .01


def projection_totals(projection):
    data = projection.national
    values = {label: endpoint(data, field) for label, field in P7_FIELDS.items()}
    values.update(dementia_4=data[:4, ENDPOINT["incident_dementia"]].sum(),
                  person_years_25=endpoint(data, "person_years"))
    if projection.eligibility is not None:
        e = projection.eligibility[:, :, 1].sum(axis=(1, 2))
        values.update(e1_dementia_4=e[:4, G_DEMENTIA].sum(),
                      e1_dementia_25=e[:, G_DEMENTIA].sum(),
                      e1_person_years_25=e[:, G_PERSON_YEARS].sum(),
                      e1_first_25=e[:, G_FIRST].sum(), e1_deaths_25=e[:, G_DEATHS].sum())
    return values


def decomposition(projections, trial_rr, trial_record):
    forecasts = {s: projection_totals(p) for s, p in projections.items()}
    base = forecasts.get("F0", {})
    trial_nums = {
        "Q0": (trial_rr, 1.),
        "Q1": (trial_record.get("intervention_incident_dementia_risk", np.nan),
               trial_record.get("control_incident_dementia_risk", np.nan)),
    }
    rows = []
    for code, label, scenario, field in Q_SPECS:
        if scenario is None:
            a, b = trial_nums[code]
        else:
            a, b = forecasts.get(scenario, {}).get(field, np.nan), base.get(field, np.nan)
        rows.append(dict(measure=code, description=label, numerator=a, denominator=b,
                         pct_change=pct(a, b), value=np.nan))
    for code, label, field, divisor in R_SPECS:
        a = (forecasts.get("F1", {}) if divisor is None else base).get(field, np.nan)
        b = base.get(divisor, np.nan) if divisor else np.nan
        value = a if divisor is None else a/b if b else np.nan
        rows.append(dict(measure=code, description=label, numerator=a, denominator=b,
                         pct_change=np.nan, value=value))
    return rows, forecasts


def decomposition_values(rows):
    return {row["measure"]: row["pct_change"] if row["measure"][0] == "Q" else row["value"]
            for row in rows}


def scenario_values(forecasts):
    values = {}
    base = forecasts.get("F0", {})
    for scenario in P7_SCENARIOS:
        for label in P7_FIELDS:
            a, b = forecasts.get(scenario, {}).get(label, np.nan), base.get(label, np.nan)
            values.update({f"{scenario}_{label}": a, f"{scenario}_vs_F0_{label}_abs": a-b,
                           f"{scenario}_vs_F0_{label}_pct": pct(a, b)})
    return values


def paired_ratio(num, den):
    small = np.isfinite(den) & (np.abs(den) < SMALL_DENOMINATOR_PP)
    valid = np.isfinite(num) & np.isfinite(den) & ~small
    ratio = np.full(np.shape(den), np.nan)
    np.divide(num, den, out=ratio, where=valid)
    return ratio, small
