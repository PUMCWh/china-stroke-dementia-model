"""Fit the simulated CRHCP trial arms to aggregate outcomes."""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import least_squares

from model_inputs import CENTER_F, TRIAL_START_F
from state_model import (D_MASK, N_STATES, S_CLASS, advance_month,
                         advance_no_stroke_flag, fatal_recurrences, monthly_probabilities)

from literature import STROKE_PR as BASELINE_STROKE_PR
TRIAL_DEATH_CONTROL = np.array([.0331,.1090])
TRIAL_PREV_CONTROL = .054
TRIAL_STROKE_CONTROL = .0828
TRIAL_STROKE_CONTROL_ALT = .0895
TRIAL_RR = .85
TRIAL_STROKE_DEATH_CONTROL = .0297
TRIAL_STROKE_DEATH_INTERVENTION = .0214
TRIAL_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TrialTargets:
    dementia_rr: float = TRIAL_RR
    hr_lt60: float = .64
    hr_ge60: float = .74
    death_rr_lt60: float = .779
    death_rr_ge60: float = .903
    stroke_control: float = TRIAL_STROKE_CONTROL
    hr_ge80: float = .95
    dementia_rr_lt65: float = .81
    dementia_rr_65_74: float = .88
    dementia_rr_ge75: float = .95

    @property
    def age_rr(self):
        return np.array([self.dementia_rr_lt65,self.dementia_rr_65_74,self.dementia_rr_ge75])

    @property
    def death_rr(self):
        return np.array([self.death_rr_lt60,self.death_rr_ge60])


CENTER_TRIAL = TrialTargets()


@dataclass
class TrialFit:
    f: float
    control_parameters: np.ndarray
    intervention_parameters: np.ndarray
    control: dict
    intervention: dict
    stroke_only_rr: float
    stroke_share: float
    stroke_only_death_rr: np.ndarray
    control_residuals: np.ndarray
    intervention_residuals: np.ndarray
    rr_bounds_solutions: dict
    targets: TrialTargets


@njit(cache=True, nogil=True)
def trial_48(ages, starts, rates, age_parameters, A, c, k, q, stroke_factors, theta, delta):
    alive = np.empty(starts.shape)
    death_by_age = np.zeros(ages.size)
    ever_stroke_by_age = np.zeros(ages.size)
    fatal_by_age = np.zeros(ages.size)
    for j in range(ages.size):
        age = ages[j]
        group = int(age >= 60)
        fx = np.array([stroke_factors[j],theta[j],delta[group],1.,1.,1.,1.])
        for sex in range(2):
            state = starts[j,sex].copy()
            unflagged = state.copy()
            temp = np.empty(N_STATES)
            temp_no_stroke = np.empty(N_STATES)
            for t in range(4):
                idx = min(age+t,100)-40
                m,mu,l,h,i,_ = rates[sex,idx]
                prob = monthly_probabilities(c[group]*m,mu,h,l,k*i,age_parameters[idx],A,fx,q)
                for _ in range(12):
                    d,_,_,_,fatal = advance_month(state,prob,temp)
                    death_by_age[j] += d
                    fatal_by_age[j] += fatal
                    if age_parameters.shape[1]>8:
                        fatal_by_age[j] += fatal_recurrences(state,prob)
                    ever_stroke_by_age[j] += advance_no_stroke_flag(unflagged,prob,temp_no_stroke)
                    state,temp = temp,state
                    unflagged,temp_no_stroke = temp_no_stroke,unflagged
            alive[j,sex] = state
    return alive,death_by_age,ever_stroke_by_age,fatal_by_age


def initial_trial(inputs, f, parameters):
    ages = inputs.trial_entry_ages
    mass = inputs.trial_entry_mass[:,None]*np.array([.39,.61])[None,:]
    previous_stroke = np.where(ages<60,.13,.204)
    baseline_dementia = f*inputs.dementia_target(parameters,trial=True)
    without = baseline_dementia/(1.+previous_stroke*(BASELINE_STROKE_PR-1))
    with_stroke = BASELINE_STROKE_PR*without
    assert (with_stroke<=1).all()
    assert np.max(np.abs((1-previous_stroke)*without+previous_stroke*with_stroke-baseline_dementia))<2e-16
    entry = np.zeros((len(ages),2,12))
    entry[:,:,6] = mass*((1-previous_stroke)*(1-without))[:,None]
    entry[:,:,7] = mass*((1-previous_stroke)*without)[:,None]
    entry[:,:,10] = mass*(previous_stroke*(1-with_stroke))[:,None]
    entry[:,:,11] = mass*(previous_stroke*with_stroke)[:,None]
    np.testing.assert_allclose(entry.sum(axis=(1,2)),inputs.trial_entry_mass,rtol=1e-13,atol=1e-15)
    return entry


def trial_outcomes(inputs, steady, entry, control, intervention=None, *, stroke_only=False,
                   recent_multiplier=None, targets=CENTER_TRIAL, age_specific=False):
    ages = inputs.trial_entry_ages
    p = steady.parameters.historical_parameters()
    A = steady.A if recent_multiplier is None else recent_multiplier
    band = np.digitize(ages,[65,75])
    theta, delta = np.ones(ages.size),np.ones(2)
    if intervention is not None:
        theta = intervention[:3][band] if age_specific else np.full(ages.size,intervention[0])
        delta = intervention[-2:]
    hr = np.ones(ages.size)
    if intervention is not None or stroke_only:
        hr = np.where(ages<60,targets.hr_lt60,targets.hr_ge60)
        if age_specific:
            hr[ages>=80] = targets.hr_ge80
    s, dead, events, fatal = trial_48(ages,entry,steady.rates,p,A,control[:2],control[2],control[3],hr,theta,delta)
    per_age_begin = entry.sum(axis=(1,2))
    np.testing.assert_allclose(s.sum(axis=(1,2))+dead,per_age_begin,rtol=3e-13,atol=1e-15)
    assert np.all((events >= fatal-1e-15) & (events <= per_age_begin+1e-15))
    assert np.all((fatal >= 0.) & (fatal <= dead))
    death = np.array([dead[g].sum()/per_age_begin[g].sum() for g in (ages<60,ages>=60)])
    previous = s[:,:,S_CLASS>0].sum()
    no_stroke = s[:,:,S_CLASS==0].sum()
    assert previous > 0 and no_stroke > 0
    dementia = D_MASK==1
    return dict(death=death,all_deaths=float(dead.sum()),stroke_deaths=float(fatal.sum()),
                prevalence=float(s[:,:,dementia].sum()/s.sum()),
                stroke_any_during_trial=float(events.sum()),stroke_history=float(previous/s.sum()),
                prev_with_stroke=float(s[:,:,(S_CLASS>0)&dementia].sum()/previous),
                prev_no_stroke=float(s[:,:,(S_CLASS==0)&dementia].sum()/no_stroke),
                prevalence_by_age=np.array([s[band==j][:,:,dementia].sum()/s[band==j].sum() for j in range(3)]))


def positive_fit(residual,start,scale,*,bounds=(1e-8,1e3)):
    # The optimizer works on positive factors; check the unscaled equations.
    lo,hi = np.log(bounds[0]),np.log(bounds[1])
    guess = np.clip(np.log(start),lo+1e-10,hi-1e-10)
    fit = least_squares(lambda z: residual(np.exp(z))/scale,guess,bounds=(lo,hi),
                        ftol=2e-11,xtol=2e-11,gtol=2e-11,max_nfev=100)
    factors = np.exp(fit.x)
    errs = residual(factors)
    if not (np.isfinite(errs).all() and np.isfinite(factors).all()):
        raise ValueError("Trial calibration produced nonfinite residuals")
    return factors,errs


def trial_start(inputs, f):
    return [np.interp(f, TRIAL_START_F, column) for column in inputs.trial_starts.T]


def fit_control(inputs,steady,f,*,initial=None,targets=CENTER_TRIAL,recent_multiplier=None):
    if initial is None:
        initial = initial_trial(inputs,f,steady.parameters)
    c,k,_ = trial_start(inputs,f)
    want = np.array([*TRIAL_DEATH_CONTROL,TRIAL_PREV_CONTROL,targets.stroke_control])

    def outcomes(x):
        return trial_outcomes(inputs,steady,initial,x,recent_multiplier=recent_multiplier,targets=targets)

    def residual(x):
        r = outcomes(x)
        return np.array([*r["death"],r["prevalence"],r["stroke_any_during_trial"]])-want

    co,error = positive_fit(residual,np.array([c,c,k,1.]),want)
    return co,outcomes(co),error


def calibrate_trial(inputs,steady,f=CENTER_F,*,intervals=False,targets=CENTER_TRIAL,recent_multiplier=None):
    initial = initial_trial(inputs,f,steady.parameters)
    control,oc,xerr = fit_control(inputs,steady,f,initial=initial,targets=targets,
                                  recent_multiplier=recent_multiplier)
    _,_,th = trial_start(inputs,f)

    def outcomes(it=None, only_stroke=False):
        return trial_outcomes(inputs,steady,initial,control,it,stroke_only=only_stroke,
                              recent_multiplier=recent_multiplier,targets=targets)

    def solve_intervention(target,guess):
        desired = np.array([target,*targets.death_rr])

        def residual(x):
            actual = outcomes(x)
            return np.array([actual["prevalence"]/oc["prevalence"],*(actual["death"]/oc["death"])])-desired

        return positive_fit(residual,guess,desired,bounds=([1e-8,.5,.5],[1e3,1.3,1.3]))

    it,ierr = solve_intervention(targets.dementia_rr,np.array([th,.85,.98]))
    oi = outcomes(it)
    only_stroke = outcomes(only_stroke=True)
    rr_s = only_stroke["prevalence"]/oc["prevalence"]
    interval = {}
    if intervals:
        for end in (.76,.95):
            interval[end] = solve_intervention(end,it)
    return TrialFit(float(f),control,it,oc,oi,rr_s,(1-rr_s)/(1-targets.dementia_rr),
                    only_stroke["death"]/oc["death"],xerr,ierr,interval,targets)


def age_specific_fit(inputs,steady,central):
    start = initial_trial(inputs,central.f,steady.parameters)
    control = central.control
    targets = central.targets
    want = np.r_[targets.age_rr,targets.death_rr]

    def outcomes(x):
        return trial_outcomes(inputs,steady,start,central.control_parameters,x,targets=targets,age_specific=True)

    def residual(x):
        a = outcomes(x)
        return np.r_[a["prevalence_by_age"]/control["prevalence_by_age"],a["death"]/control["death"]] - want

    c = central.intervention_parameters
    est,errs = positive_fit(residual,np.r_[np.repeat(c[0],3),c[1:]],want,
                            bounds=([.3,.3,.3,.5,.5],[1.3,1.3,1.3,1.3,1.3]))
    return est,outcomes(est),errs


def maximum_residual(fit):
    err = [*fit.control_residuals, *fit.intervention_residuals]
    for _,ends in fit.rr_bounds_solutions.items():
        err.extend(ends[1])
    return max(abs(r) for r in err)


def calibration_row(fit):
    c_lt,c_ge,k,q = fit.control_parameters
    theta,dl,dg = fit.intervention_parameters
    central_residual = max(abs(r) for r in [*fit.control_residuals, *fit.intervention_residuals])
    d = dict(f=fit.f,c_lt60=c_lt,c_ge60=c_ge,k=k,q=q,theta_d=theta,
             delta_lt60=dl,delta_ge60=dg,rr_s=fit.stroke_only_rr,stroke_mediated_share=fit.stroke_share,
             max_absolute_residual=central_residual,
             g10_pass=bool(central_residual<1e-6))
    for name, val in zip(["c_death_lt60","c_death_ge60","c_dementia_survivors","c_any_stroke"],
                         fit.control_residuals):
        d[f"residual_{name}"] = val
    for name, val in zip(["i_dementia_rr","i_death_rr_lt60","i_death_rr_ge60"],
                         fit.intervention_residuals):
        d[f"residual_{name}"] = val
    for rr,(params,err) in fit.rr_bounds_solutions.items():
        label = "076" if rr==.76 else "095"
        d.update({f"theta_d_at_rr{label}":params[0],f"delta_lt60_at_rr{label}":params[1],
                  f"delta_ge60_at_rr{label}":params[2],f"max_abs_residual_at_rr{label}":np.abs(err).max()})
    return d


def checks_row(fit):
    c,it = fit.control,fit.intervention
    prev = c["prevalence_by_age"]
    sr = it["stroke_any_during_trial"]/c["stroke_any_during_trial"]
    return dict(f=fit.f,control_death_48=c["all_deaths"],trial_control_death_48=.084,
                control_dementia_survivor_prevalence=c["prevalence"],
                intervention_dementia_survivor_prevalence=it["prevalence"],
                overall_dementia_rr=it["prevalence"]/c["prevalence"],
                intervention_death_48=it["all_deaths"],trial_intervention_death_48=.073,
                control_dementia_lt65=prev[0],trial_control_dementia_lt65=.0241,
                control_dementia_65_74=prev[1],trial_control_dementia_65_74=.0732,
                control_dementia_ge75=prev[2],trial_control_dementia_ge75=.1664,
                control_in_trial_stroke=c["stroke_any_during_trial"],trial_control_in_trial_stroke=.0828,
                intervention_in_trial_stroke=it["stroke_any_during_trial"],trial_intervention_in_trial_stroke=1055/17407,
                in_trial_stroke_rr=sr,trial_in_trial_stroke_rr=.732,in_trial_stroke_rr_difference=sr-.732,
                g11_pass=bool(abs(sr-.732)<=.05),
                control_survivor_stroke_history=c["stroke_history"],trial_control_survivor_stroke_history=.219,
                control_stroke_history_difference=c["stroke_history"]-.219,
                intervention_survivor_stroke_history=it["stroke_history"],trial_intervention_survivor_stroke_history=.212,
                control_prev_with_stroke=c["prev_with_stroke"],trial_control_prev_with_stroke=.1210,
                control_prev_no_stroke=c["prev_no_stroke"],trial_control_prev_no_stroke=.0352,
                intervention_prev_with_stroke=it["prev_with_stroke"],trial_intervention_prev_with_stroke=.1007,
                intervention_prev_no_stroke=it["prev_no_stroke"],trial_intervention_prev_no_stroke=.0312)
