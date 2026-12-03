"""Summarize cohort lifetime and delayed-start results."""
import numpy as np
import pandas as pd

from cohort_lifetime import LIFE_FIELDS, SEX_GROUPS, START_AGES
from scenarios import endpoint
from state_model import G_PERSON_YEARS, G_STROKE_HISTORY_NO_D_PERSON_YEARS
from uncertainty import LIFE_FIELDS as ARCHIVED_LIFE_FIELDS, cohort_key

ANALYSIS_SCENARIOS = ("F0","F1","F3","F4","F1n")
PY_FIELDS = ("cumulative_person_years","cumulative_eligible_person_years",
             "cumulative_stroke_dementia_free_person_years","cumulative_stroke_history_without_dementia_person_years",
             "cumulative_dementia_person_years")
PY_SENS_FIELDS = (PY_FIELDS[0],PY_FIELDS[2],PY_FIELDS[4])
SENS_LIFE_FIELDS = (
    "life_expectancy_at_40","stroke_and_dementia_free_life_expectancy","dementia_free_life_expectancy",
    "years_with_stroke_history_without_dementia","years_with_dementia","dementia_lifetime_risk_through_100",
    "first_stroke_lifetime_risk_through_100","stroke_or_dementia_lifetime_risk_through_100",
    "mean_age_incident_dementia",
)
from paths import BASE_YEAR

DELAY_YEARS = tuple(s+BASE_YEAR-2025 for s in (2031,2036,2041))
DELAY_FIELDS = ("first_stroke_total","stroke_deaths","deaths","incident_dementia",
                "person_years","stroke_dementia_free_person_years","dementia_end")
BASE_DELAY_KEYS = {
    "first_stroke_total":"cumulative_first_stroke","stroke_deaths":"cumulative_stroke_deaths",
    "deaths":"cumulative_deaths","incident_dementia":"cumulative_incident_dementia",
    "person_years":PY_FIELDS[0],"stroke_dementia_free_person_years":PY_FIELDS[2],
    "dementia_end":"dementia_2050",
}
LIFE_PROBABILITIES = ("disease_free_gain_exceeds_life_gain","stroke_or_dementia_years_reduced",
                      "dementia_years_reduced")
RESULT_FILES = {"H3": "H3_sensitivity_lifetime.csv"}


def projection_person_years(projection):
    data = projection.national
    trace = projection.eligibility
    assert trace is not None
    values = [endpoint(data,"person_years"),trace[:,:,1,:,G_PERSON_YEARS].sum(),
              endpoint(data,"stroke_dementia_free_person_years"),
              trace[:,:,:,:,G_STROKE_HISTORY_NO_D_PERSON_YEARS].sum(),
              endpoint(data,"dementia_person_years")]
    np.testing.assert_allclose(values[0],sum(values[2:]),rtol=2e-13)
    return dict(zip(PY_FIELDS,values))


def delay_totals(projection):
    data = projection.national
    return {field:endpoint(data,field) for field in DELAY_FIELDS}




def py_draw_key(s,field,statistic="absolute"):
    if statistic=="absolute":
        # R5 and this field both represent F1 eligible person-years.
        return "R5" if s=="F1" and field==PY_FIELDS[1] else f"{s}_{field}"
    suffix = "abs" if statistic=="difference" else "pct"
    return f"{s}_vs_F0_{field}_{suffix}"


def life_draw_key(age,s,sex,field):
    if age==40 and s in ("F0","F1","F3","F4") and field in ARCHIVED_LIFE_FIELDS:
        return cohort_key(s,sex,field)
    return f"cohort_age{age}_{s}_{sex}_{field}"


def delay_draw_key(start_year,field):
    return f"delay_start{start_year}_{field}"




def extension_values(years,lifetime,delays):
    values = {}
    baseline = years["F0"]
    for s,cur in years.items():
        for field in PY_FIELDS:
            values[py_draw_key(s,field)] = cur[field]
            values[py_draw_key(s,field,"difference")] = cur[field]-baseline[field]
            values[py_draw_key(s,field,"percent")] = 100.*(cur[field]/baseline[field]-1.)
    for row in lifetime:
        for field in LIFE_FIELDS:
            values[life_draw_key(row["start_age"],row["scenario"],row["sex"],field)] = row[field]
    for y,quantities in delays.items():
        values.update({delay_draw_key(y,f):value for f,value in quantities.items()})
    return values


def quantiles(values,point,prefix):
    valid = np.asarray(values,dtype=float)
    valid = valid[np.isfinite(valid)]
    lo,med,hi = np.percentile(valid,[2.5,50.,97.5]) if len(valid) else (np.nan,)*3
    return {f"{prefix}_median":med,f"{prefix}_p025":lo,f"{prefix}_p975":hi,
            f"{prefix}_deterministic":point}


def life_summary(draws,h1):
    points = h1.set_index(["start_age","scenario","sex"])
    assert points.index.is_unique
    out = []
    for age in START_AGES:
        for s in ANALYSIS_SCENARIOS:
            for sex in SEX_GROUPS:
                k = (age,s,sex)
                base = (age,"F0",sex)
                a,b = points.loc[k],points.loc[base]
                changes,point_changes = {},{}
                for f in LIFE_FIELDS:
                    raw = draws[life_draw_key(*k,f)].to_numpy(float)
                    ref = draws[life_draw_key(*base,f)].to_numpy(float)
                    shared = np.isfinite(raw)&np.isfinite(ref)
                    diff = raw-ref
                    changes[f],point_changes[f] = diff,a[f]-b[f]
                    out.append(dict(start_age=age,scenario=s,sex=sex,measure=f,statistic="percentiles",
                                    effective_draws=int(shared.sum()),
                                    **quantiles(raw,a[f],"absolute"),
                                    **quantiles(diff,a[f]-b[f],"difference")))
                if s=="F0":
                    continue
                labels = ("stroke_and_dementia_free_life_expectancy","life_expectancy_at_40",
                          "years_with_stroke_or_dementia","years_with_dementia")
                arrays = [changes[f] for f in labels]
                point_values = [point_changes[f] for f in labels]
                usable = np.logical_and.reduce([np.isfinite(x) for x in arrays])
                flags = (arrays[0]>arrays[1],arrays[2]<0.,arrays[3]<0.)
                point_flags = (point_values[0]>point_values[1],point_values[2]<0.,point_values[3]<0.)
                for name,flag,point_status in zip(LIFE_PROBABILITIES,flags,point_flags):
                    n,hits = int(usable.sum()),int(flag[usable].sum())
                    out.append(dict(start_age=age,scenario=s,sex=sex,measure=name,statistic="proportion",
                                    effective_draws=n,reduction_draws=hits,share=hits/n if n else np.nan,
                                    deterministic_indicator=int(point_status)))
    return pd.DataFrame(out)




def delay_summary(draws,center):
    out = []
    for y in DELAY_YEARS:
        for f in DELAY_FIELDS:
            raw = draws[delay_draw_key(y,f)]
            for ref in ("F0","F1"):
                base = draws[f"{ref}_{BASE_DELAY_KEYS[f]}"]
                diff = raw-base
                point,ref_point = center[y][f],center[ref][f]
                out.append(dict(start_year=y,measure=f,reference=ref,effective_draws=int(diff.notna().sum()),
                                deterministic_delayed_total=point,deterministic_reference_total=ref_point,
                                **quantiles(diff,point-ref_point,"difference")))
    return pd.DataFrame(out)
