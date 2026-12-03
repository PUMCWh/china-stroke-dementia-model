"""Define intervention effects and structural sensitivity settings."""
from dataclasses import dataclass, replace

from literature import STROKE_PR_MISCLASSIFICATION_ADJUSTED

import numpy as np
import pandas as pd
from numba import njit

from model_inputs import AGES, CENTER_F, POSTTRIAL_W, SEXES, YEARS, write_csv
from natural_history import (AGE5_LABELS, CalibrationError, ENDPOINT,
                             calibrate_steady, project)
from state_model import (D_MASK, E_MASK, MU, NO_EFFECT, S_CLASS,
                         equal_eligibility_parameters, monthly_probabilities, mortality_factors,
                         resident_counts, run_year_with_counts)
from trial_calibration import (CENTER_TRIAL, TRIAL_STROKE_CONTROL_ALT, TRIAL_TOLERANCE,
                                age_specific_fit, calibrate_trial)

SCENARIOS = {
    "F0": "Current care",
    "F1": "Intensive blood-pressure control",
    "F1u": "Intensive blood pressure treatment with unscaled trial effects",
    "F1a": "Blood-pressure control, effect on stroke only",
    "F1b": "Intensive blood pressure treatment without a direct background mortality effect",
    "F1c": "Intensive blood pressure treatment without a direct dementia effect at ages 75 and older",
    "F1g": "Intensive blood pressure treatment with age-specific effects",
    "F1w": "Blood-pressure control, reduction in blood pressure 69% of that in the main analysis",
    "F1t": "Blood-pressure control, reduction in blood pressure declining linearly to 50% of that in the main analysis by 2050",
    "F2": "Lipid lowering in stroke survivors",
    "F3": "Lipid lowering in stroke survivors and in adults aged 70 years and older without stroke",
    "F3u": "Lipid lowering with unscaled trial effects",
    "F4": "Intensive blood-pressure control and lipid lowering",
}
PREVALENCE = ("dementia_end","stroke_survivors_end")
CORE_SCENARIOS = ("F1","F3","F4")
F1W_WEIGHT = POSTTRIAL_W


@dataclass
class ParameterRun:
    steady: object
    trial: object
    projections: dict
    age_fit: np.ndarray | None
    age_fit_error: str = ""


class StepFailed(CalibrationError):
    def __init__(self, step, cause, steady=None, trial=None):
        super().__init__(str(cause))
        self.step,self.cause = step,cause
        self.steady,self.trial = steady,trial


def effects_for(inputs, parameters, scenario, trials, age_fit=None, *,
                lifetime=False, lipid_usage=None, lipid_hazards=None,
                dementia_exponent_multiplier=None):
    ages = AGES if lifetime else np.minimum(AGES+1,100)
    n_years = 1 if lifetime else len(YEARS)-1
    effect = np.broadcast_to(NO_EFFECT,(n_years,len(SEXES),len(AGES),len(NO_EFFECT))).copy()
    if scenario.startswith("F1") or scenario=="F4":
        fit = trials[CENTER_F]
        theta,dl,dg = fit.intervention_parameters
        stroke = np.where(ages<60,fit.targets.hr_lt60,fit.targets.hr_ge60)
        dementia = np.full(len(AGES),theta)
        if scenario in {"F1g","F1n"}:
            dl,dg = age_fit[-2:]
            dementia = age_fit[:3][np.digitize(ages,[65,75])]
            if scenario=="F1g":
                stroke[ages>=80] = fit.targets.hr_ge80
        delta = np.where(ages<60,dl,dg)
        if scenario=="F1h":
            stroke[:] = 1.
            delta[:] = 1.
        if scenario in {"F1a","F1b"}:
            delta[:] = 1.
        if scenario=="F1a":
            dementia[:] = 1.
        if scenario=="F1c":
            dementia[ages>=75] = 1.
        x = inputs.x_for(parameters)[:,ages-40]
        if scenario=="F1u":
            x[:] = 1.
        if scenario=="F1w":
            x *= F1W_WEIGHT
        time_scale = np.linspace(1.,.5,n_years) if scenario=="F1t" else np.ones(n_years)
        exponent = x[None,:,:]*time_scale[:,None,None]
        effect[:,:,:,0] = stroke[None,None,:]**exponent
        dementia_exponent = exponent if dementia_exponent_multiplier is None else dementia_exponent_multiplier*exponent
        effect[:,:,:,1] = dementia[None,None,:]**dementia_exponent
        effect[:,:,:,2] = delta[None,None,:]**exponent
    if scenario in {"F2","F3","F3u","F4"}:
        u_s,u70 = inputs.lipid_usage if lipid_usage is None else lipid_usage
        h1,h2 = inputs.lipid_hazards if lipid_hazards is None else lipid_hazards
        if scenario=="F3u":
            h1,h2 = .84,.868
        effect[:,:,:,3] = u_s+(1-u_s)*h1
        if scenario!="F2":
            effect[:,:,ages>=70,4] = u70+(1-u70)*h2
    return effect


def all_projections(inputs, steady, trials, baseline, scenarios, age_fit=None, *,
                    lipid_usage=None, lipid_hazards=None, detail=False,
                    trace_eligibility=(),retain_kappa=False,gradient_fit=None,frozen_reference=None):
    results = {"F0":baseline}
    reference = baseline.reference if frozen_reference is None else frozen_reference
    for name in scenarios:
        if name=="F0":
            continue
        try:
            fit_by_age = gradient_fit if name=="F1n" else age_fit
            fx = effects_for(inputs,steady.parameters,name,trials,fit_by_age,
                             lipid_usage=lipid_usage,lipid_hazards=lipid_hazards)
            results[name] = project(inputs,steady,effects=fx,frozen_reference=reference,
                                    detail=detail and name in CORE_SCENARIOS,
                                    trace_eligibility=name in trace_eligibility,retain_kappa=retain_kappa,
                                    equal_eligibility=name=="FE")
        except CalibrationError as exc:
            raise StepFailed(name,exc) from exc
    return results


def run_parameter_set(inputs, parameters, *, method="M1", f=CENTER_F, targets=CENTER_TRIAL,
                      scenarios=CORE_SCENARIOS, lipid_usage=None, lipid_hazards=None, steady=None,
                      trace_eligibility=(),allow_age_fit_failure=False):
    if steady is None:
        try:
            steady = calibrate_steady(inputs,parameters,method)
        except (CalibrationError, ValueError, FloatingPointError) as exc:
            raise StepFailed("D_steady",exc) from exc
    try:
        trial = calibrate_trial(inputs,steady,f,targets=targets)
    except (ValueError, FloatingPointError) as exc:
        raise StepFailed("E_trial",exc) from exc
    if np.max(np.abs(trial.control_residuals))>=TRIAL_TOLERANCE:
        raise StepFailed("E_control","control equation residual "
                         f"{np.max(np.abs(trial.control_residuals)):.9g} exceeds tolerance")
    if np.max(np.abs(trial.intervention_residuals))>=TRIAL_TOLERANCE:
        val = np.max(np.abs(trial.intervention_residuals))
        raise StepFailed("E_intervention",f"intervention equation residual {val:.9g} exceeds tolerance")
    age = None
    age_fit_error = ""
    if "F1g" in scenarios:
        try:
            age,_,err = age_specific_fit(inputs,steady,trial)
            if not np.isfinite(err).all():
                age_fit_error = "nonfinite residual in age-specific fit"
            elif np.max(np.abs(err))>=TRIAL_TOLERANCE:
                j = int(np.argmax(np.abs(err)))
                labels = ("dementia_lt65","dementia_65_74","dementia_ge75","death_lt60","death_ge60")
                fitted = ",".join(f"{x:.8g}" for x in age)
                age_fit_error = f"{labels[j]} residual {err[j]:.9g}; bounded solution {fitted}"
        except (ValueError,FloatingPointError) as exc:
            age_fit_error = str(exc)
        if age_fit_error:
            if not allow_age_fit_failure:
                raise StepFailed("E_age_specific",age_fit_error,steady,trial)
            age = None
            scenarios = tuple(s for s in scenarios if s!="F1g")
    try:
        baseline = project(inputs,steady,trace_eligibility="F0" in trace_eligibility)
    except CalibrationError as exc:
        raise StepFailed("F0",exc,steady,trial) from exc
    projs = all_projections(inputs,steady,{CENTER_F:trial},baseline,scenarios,age,
                            lipid_usage=lipid_usage,lipid_hazards=lipid_hazards,
                            trace_eligibility=trace_eligibility)
    return ParameterRun(steady,trial,projs,age,age_fit_error)


def pct(a,b):
    return 100*(a/b-1) if b!=0 else np.nan




def run_scenarios(inputs, steady, trials, baseline, age_fit):
    results = all_projections(inputs,steady,trials,baseline,SCENARIOS,age_fit,detail=True)
    frames = {name:x.frame() for name,x in results.items()}
    annual = pd.concat([f.assign(scenario=s,scenario_name=SCENARIOS[s]) for s,f in frames.items()],
                       ignore_index=True)
    annual = annual[["scenario","scenario_name"]+[c for c in annual.columns if c not in {"scenario","scenario_name"}]]
    write_csv(annual,"F1_scenarios_yearly.csv")
    write_age_outputs(results)
    return results


@njit(cache=True, nogil=True)
def lifetime_path(rates, start, age_p, A, effects):
    flow = np.zeros((2,9))
    tail = np.empty((2,5))
    for sex in range(2):
        state = start[sex].copy()
        for a in range(rates.shape[1]-1):
            m,mu,l,h,i,_ = rates[sex,a]
            probs = monthly_probabilities(m,mu,h,l,i,age_p[a],A,effects[sex,a])
            state,stats = run_year_with_counts(state,probs,a+40.)
            flow[sex] += stats
        n,nd,_,healthy = resident_counts(state)
        m,mu,l,_,_,_ = rates[sex,-1]
        p = age_p[-1]
        fx = effects[sex,-1]
        death = np.empty(state.size)
        mrr = mortality_factors(p,mu)
        for j in range(state.size):
            e,s,d = E_MASK[j],S_CLASS[j],D_MASK[j]
            background = m*mrr[j]*(fx[2] if e and not d else 1.)
            fatal = l*(p[0]*fx[0] if e else 1.)*(1.-p[7])*fx[4] if not s else 0.
            if s and len(p)>8:
                fatal = p[6]*p[8]*(fx[0] if e else 1.)*fx[3]
            death[j] = background + fatal
        remain = n/np.dot(state,death)
        tail[sex] = np.array([n,remain,n*remain,nd*remain,healthy*remain])
    return flow,tail


def lifetime_rows(inputs, steady, trials, *, lipid_usage=None, lipid_hazards=None,
                  scenarios=("F0","F1","F3","F4"),age_fit=None,gradient_fit=None):
    rows = []
    d0 = steady.states[:,0,1::2].sum(axis=1)
    prior0 = steady.states[:,0,S_CLASS>0].sum(axis=1)
    age_parameters = steady.parameters.historical_parameters()
    for scenario in scenarios:
        fit_by_age = gradient_fit if scenario=="F1n" else age_fit
        effects = effects_for(inputs,steady.parameters,scenario,trials,fit_by_age,lifetime=True,
                              lipid_usage=lipid_usage,lipid_hazards=lipid_hazards)[0]
        rates,parameters = steady.rates,age_parameters
        if scenario=="FE":
            rates = rates.copy()
            rates[:,:,MU] = 1.
            parameters = equal_eligibility_parameters(age_parameters)
        f,t = lifetime_path(rates,steady.states[:,0],parameters,steady.A,effects)
        np.testing.assert_allclose(f[:,0]+t[:,0],1.,atol=5e-13)
        for sex,weights in ((SEXES[0],np.array([1.,0.])),(SEXES[1],np.array([0.,1.])),
                            ("both_1_to_1",np.array([.5,.5]))):
            m = weights@f
            tail = weights@t
            life = m[4]+tail[2]
            with_dementia = m[5]+tail[3]
            new_d = m[3]
            first = m[1]+m[8]
            rows.append(dict(scenario=scenario,sex=sex,life_expectancy_at_40=life,
                             dementia_free_life_expectancy=life-with_dementia,
                             stroke_and_dementia_free_life_expectancy=m[6]+tail[4],
                             years_with_dementia=with_dementia,
                             dementia_lifetime_risk_through_100=weights@d0+new_d,
                             first_stroke_lifetime_risk_through_100=first,
                             mean_age_incident_dementia=m[7]/new_d,
                             baseline_dementia_fraction=weights@d0,
                             baseline_prior_stroke_fraction=weights@prior0,
                             incident_dementia_fraction=new_d,
                             first_stroke_fatal_fraction=m[8],survivors_at_100=tail[0],
                             probability_weighted_tail_years=tail[2]))
    return rows




def endpoint(data, field):
    if field in PREVALENCE:
        return data[-1,ENDPOINT[field]]
    return data[:,ENDPOINT[field]].sum()



def write_age_outputs(results):
    f8 = []
    for scenario in ("F0","F1","F3","F4"):
        p = results[scenario]
        for year in (int(YEARS[0]),2030,2040,2050):
            for sex,name in enumerate(SEXES):
                for a,label in enumerate(AGE5_LABELS):
                    n,d,s = p.age_stocks[year-int(YEARS[0]),sex,a]
                    f8.append(dict(scenario=scenario,year=year,sex=name,age_group=label,
                                   population=n,dementia=d,stroke_survivors=s))
    write_csv(f8,"F8_prevalence_by_age.csv")


def structural_settings(p):
    specs = [
        ("reference","none","reference","M1",CENTER_F,{}),
        ("f_0","f",0.,"M1",0.,{}),("f_025","f",.25,"M1",.25,{}),("f_050","f",.50,"M1",.50,{}),
        ("nonfatal_u0","u",0.,"M1",CENTER_F,{"u":0.}),("nonfatal_u1","u",1.,"M1",CENTER_F,{"u":1.}),
        ("nonfatal_S1","nonfatal_mode","S1","M1",CENTER_F,{"nonfatal_mode":"S1"}),
        ("nonfatal_flat","nonfatal_mode",.5237,"M1",CENTER_F,{"nonfatal_mode":"constant"}),
        ("no_stroke_prevalence_alignment","align_stroke",False,"M1",CENTER_F,{"align_stroke":False}),
        ("charls_stroke_prevalence","stroke_curve","charls","M1",CENTER_F,{"stroke_curve":"charls"}),
        ("mrr_s_by_age","mrr_s","2.465/1.236","M1",CENTER_F,{"mrr_s":2.465,"mrr_s_old":1.236}),
        ("calibration_M2","calibration","M2","M2",CENTER_F,{}),
        ("calibration_M3","calibration","M3","M3",CENTER_F,{}),
    ]
    for label,key,value in [("pr_411","pr_target",STROKE_PR_MISCLASSIFICATION_ADJUSTED),("rr_ed_1","rr_ed",1.),("rr_ed_2","rr_ed",2.),
                            ("mrr_d_167","mrr_d",1.67),("mrr_d_273","mrr_d",2.73),("recurrence_005","rho",.05),
                            ("eligible_charls","eligibility_curve","charls"),("eligible_support","eligibility_curve","support"),
                            ("sbp_reference_1298","sbp_reference",129.8),("sbp_reference_1398","sbp_reference",139.8),
                            ("sbp_corrected_c7","eligibility_curve","corrected_sbp")]:
        specs.append((label,key,value,"M1",CENTER_F,{key:value}))
    specs.append(("stroke_trial_target_0895","stroke_control",TRIAL_STROKE_CONTROL_ALT,"M1",CENTER_F,{}))
    assert len(specs)==25
    return [(label,key,value,method,f,replace(p,**changes)) for label,key,value,method,f,changes in specs]
