"""Draw parameters and calculate outcomes in paired model runs."""
from dataclasses import replace

import numpy as np
import pandas as pd

from fatality import DRAW_FIELDS
from literature import STROKE_PR, STROKE_PR_LOG_SD
from model_inputs import CENTER_F, YEARS
from natural_history import ENDPOINT, PhysicalMortalityError
from scenarios import StepFailed, endpoint, lifetime_rows, run_parameter_set
from trial_calibration import CENTER_TRIAL, maximum_residual

SEED = 20261124
N_DRAWS = 1000
P_SCENARIOS = ("F0","F1","F1u","F1a","F1b","F1g","F3","F4")
STOCK_SCENARIOS = ("F0","F1","F3","F4")
P_FIELDS = {
    "cumulative_first_stroke":"first_stroke_total",
    "cumulative_stroke_deaths":"stroke_deaths",
    "cumulative_incident_dementia":"incident_dementia",
    "cumulative_deaths":"deaths",
    "dementia_2050":"dementia_end",
    "stroke_survivors_2050":"stroke_survivors_end",
    "cumulative_stroke_dementia_free_person_years":"stroke_dementia_free_person_years",
}
YEAR_FIELDS = ("first_stroke_total","stroke_deaths","incident_dementia","deaths","dementia_end","stroke_survivors_end")
LIFE_FIELDS = ("life_expectancy_at_40","dementia_free_life_expectancy","stroke_and_dementia_free_life_expectancy",
               "years_with_dementia","dementia_lifetime_risk_through_100","first_stroke_lifetime_risk_through_100",
               "mean_age_incident_dementia")
STROKE_ANCHORS = ("40_49","50_59","60_69","70_79","80plus")
DEFAULT_SCALING = (2.707/3.43,.81*2.710/3.27)


def design():
    rng = np.random.default_rng(SEED)

    def ln(median,sigma):
        return rng.lognormal(np.log(median),sigma,N_DRAWS)

    cols = {
        "trial_dementia_rr":ln(.85,.0569),
        "trial_stroke_hr_lt60":ln(.64,.0825),
        "trial_stroke_hr_ge60":ln(.74,.0446),
        "trial_death_rr_lt60":.779*ln(1.,.0992),
        "trial_death_rr_ge60":.903*ln(1.,.0424),
        "f":rng.uniform(0.,.25,N_DRAWS),
        "rr_es":ln(2.014,.0724),
        "mrr_e":ln(1.422,.0580),
        "mrr_s":ln(1.706,.1161),
        "rr_ed":ln(1.2,.0615),
        "mrr_d":ln(1.94,.2537),
        "rr_c":ln(1.69,.0647),
        "pr_target":ln(STROKE_PR,STROKE_PR_LOG_SD),
        "rho":rng.triangular(.02,.029,.06,N_DRAWS),
        "u":rng.uniform(0.,1.,N_DRAWS),
    }
    for a,sigma in zip(STROKE_ANCHORS,(.0712,.0373,.0278,.0258,.0324)):
        cols[f"stroke_rate_multiplier_{a}"] = ln(1.,sigma)
    cols.update(prevalence_odds_multiplier=ln(1.,.05),eligibility_multiplier=ln(1.,.03),
                sbp_reference=rng.normal(134.8,2.5,N_DRAWS),lipid_l1_unscaled=ln(.84,.0848),
                lipid_l2_per_mmol=ln(.84,.0272),u_s=rng.beta(113,400,N_DRAWS),
                u_70=rng.beta(215,2858,N_DRAWS))
    cols.update(trial_dementia_rr_lt65=ln(.81,.1189),trial_dementia_rr_65_74=ln(.88,.0893),
                trial_dementia_rr_ge75=ln(.95,.0968),trial_stroke_hr_ge80=ln(.95,.1768))
    names = tuple(cols)
    assert len(names)==31 and all(len(x)==N_DRAWS for x in cols.values())
    return pd.DataFrame({"draw_id":np.arange(1,N_DRAWS+1),**cols}),names







def extract_results(fit,projections):
    theta,d0,d1 = fit.intervention_parameters
    values = dict(theta_d=theta,delta_lt60=d0,delta_ge60=d1,stroke_mediated_share=fit.stroke_share)
    raw = {s:{label:endpoint(projections[s].national,field) if s in projections else np.nan
              for label,field in P_FIELDS.items()} for s in P_SCENARIOS}
    for s in P_SCENARIOS:
        for label,value in raw[s].items():
            values[f"{s}_{label}"] = value
            if s=="F0":
                continue
            base = raw["F0"][label]
            values[f"{s}_vs_F0_{label}_abs"] = value-base
            values[f"{s}_vs_F0_{label}_pct"] = 100.*(value/base-1.)
    for s in ("F1","F1g","F4"):
        for label in ("dementia_2050","cumulative_incident_dementia"):
            values[f"{s}_reduces_{label}"] = int(raw[s][label]<raw["F0"][label]) if s in projections else np.nan
    return values


def years_array(projections):
    columns = [ENDPOINT[c] for c in YEAR_FIELDS]
    return np.stack([projections[s].national[:,columns] for s in STOCK_SCENARIOS])


def cohort_key(s,sex,field):
    return f"cohort_{s}_{sex}_{field}"


def cohort_values(rows):
    return {cohort_key(t["scenario"],t["sex"],m):t[m] for t in rows for m in LIFE_FIELDS}


def execute_draw(inputs,p,draw,*,on_run=None,trace_eligibility=(),extra_scenarios=()):
    targets = replace(CENTER_TRIAL,dementia_rr=draw["trial_dementia_rr"],
                      hr_lt60=draw["trial_stroke_hr_lt60"],hr_ge60=draw["trial_stroke_hr_ge60"],
                      death_rr_lt60=draw["trial_death_rr_lt60"],death_rr_ge60=draw["trial_death_rr_ge60"],
                      hr_ge80=draw["trial_stroke_hr_ge80"],dementia_rr_lt65=draw["trial_dementia_rr_lt65"],
                      dementia_rr_65_74=draw["trial_dementia_rr_65_74"],dementia_rr_ge75=draw["trial_dementia_rr_ge75"])
    dp = replace(p,stroke_rate_multipliers=tuple(draw[f"stroke_rate_multiplier_{a}"] for a in STROKE_ANCHORS),
                 **{key:draw[key] for key in ("rr_es","mrr_e","mrr_s","rr_ed","mrr_d","rr_c","pr_target","rho",
                                              "u","prevalence_odds_multiplier","eligibility_multiplier","sbp_reference")})
    if p.fatality_30day is not None:
        dp = replace(dp,fatality_30day=tuple(draw[k] for k in DRAW_FIELDS))
    usage = (draw["u_s"],draw["u_70"])
    hazards = (draw["lipid_l1_unscaled"]**DEFAULT_SCALING[0],draw["lipid_l2_per_mmol"]**DEFAULT_SCALING[1])
    row = dict(draw,lipid_H1_scaled=hazards[0],lipid_H2_scaled=hazards[1])
    try:
        run = run_parameter_set(inputs,dp,f=draw["f"],targets=targets,scenarios=(*P_SCENARIOS[1:],*extra_scenarios),
                                lipid_usage=usage,lipid_hazards=hazards,trace_eligibility=trace_eligibility,
                                allow_age_fit_failure=True)
    except StepFailed as exc:
        row.update(status="failed",failure_step=exc.step,failure_detail=str(exc),F1g_fit_status="unavailable",F1g_failure_detail=exc.step)
        if isinstance(exc.cause,PhysicalMortalityError):
            er = exc.cause
            row.update(failure_sex=er.sex,failure_age=er.age,failure_year=er.year,
                       failure_m_ref=er.m_ref,failure_mu_e=er.mu_e)
        if on_run is not None:
            on_run(None,exc)
        return row,None
    steady,fit = run.steady,run.trial
    th0,th1,th2,d0,d1 = run.age_fit if run.age_fit is not None else (np.nan,)*5
    life = lifetime_rows(inputs,steady,{CENTER_F:fit},lipid_usage=usage,lipid_hazards=hazards)
    row.update(status="estimated",failure_step="",failure_detail="",A=steady.A,
               F1g_fit_status="estimated" if run.age_fit is not None else "failed",
               F1g_failure_detail=run.age_fit_error,
               c_lt60=fit.control_parameters[0],c_ge60=fit.control_parameters[1],
               k=fit.control_parameters[2],q=fit.control_parameters[3],rr_s=fit.stroke_only_rr,
               max_absolute_E_residual=maximum_residual(fit),
               age_theta_lt65=th0,age_theta_65_74=th1,age_theta_ge75=th2,age_delta_lt60=d0,age_delta_ge60=d1)
    row.update(extract_results(fit,run.projections))
    row.update(cohort_values(life))
    if on_run is not None:
        on_run(run,None)
    return row,years_array(run.projections)








def yearly_bands(draw_years,deterministic):
    rows = []
    n = len(draw_years)
    for j,s in enumerate(STOCK_SCENARIOS):
        current = draw_years[:,j]
        center = deterministic[j]
        options = [("absolute",current,center)]
        if s!="F0":
            options.append(("difference_vs_F0",current-draw_years[:,0],center-deterministic[0]))
        for typ,result,ref in options:
            percentiles = (np.percentile(result,[2.5,50.,97.5],axis=0) if n
                           else np.full((3,*ref.shape), np.nan))
            for yi,year in enumerate(YEARS[1:]):
                for k,field in enumerate(YEAR_FIELDS):
                    lo,med,hi = percentiles[:,yi,k]
                    rows.append(dict(scenario=s,year=year,measure=field,statistic=typ,successful_draws=n,
                                     median=med,p025=lo,p975=hi,deterministic=ref[yi,k]))
    return rows
