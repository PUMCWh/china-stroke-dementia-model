"""Calibrate starting states and project annual population outcomes."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import brentq, least_squares

from model_inputs import (AGES, CENTER_F, SEXES, YEARS, STROKE_AGES, STROKE_PREVALENCE,
                          STROKE_PREV_SEX, STROKE_SEX_MODIFIERS, stroke_incidence_age)
from state_model import (AGE5, D_MASK, N_STATES, NO_EFFECT, S_CLASS, H, I0, KAPPA,
                         RAW_M, RAW_MU, USED_M, USED_MU, NONPOSITIVE_FLOOR,
                         ELIGIBILITY_COLUMNS, G_START, G_END, G_D_END, G_S_END,
                         eligibility_stock, equal_eligibility_parameters, independent_start,
                         monthly_probabilities, mortality_pair, resident_counts, run_months,
                         run_year_with_counts)

MOMENT_TOL = 2e-11
AFTER_STROKE_1YEAR = .074
AFTER_STROKE_5YEAR = .331
M3_STROKE_D_PR = 3.44
MOMENT_E, MOMENT_D, H_CLIP, I_CLIP, PROFILED, MOMENT_S, K_LOW, K_HIGH = range(8)
PROJECTION_COLUMNS = [
    "population_start", "population_end", "deaths", "first_stroke_nonfatal",
    "all_stroke_events_nonfatal", "incident_dementia", "dementia_end",
    "stroke_survivors_end", "person_years", "dementia_person_years",
    "stroke_dementia_free_person_years", "dementia_onset_age_numerator",
    "wpp_population", "wpp_deaths", "start_population_mortality_hazard_sum",
    "stroke_deaths", "first_stroke_total", "all_stroke_events_total",
    "eligible_population_start","eligible_age40_79_population_start",
]
ENDPOINT = {field:j for j,field in enumerate(PROJECTION_COLUMNS)}
STROKE_DEATHS_INDEX = ENDPOINT["stroke_deaths"]
STROKE_TOTAL_INDEX = ENDPOINT["all_stroke_events_total"]
AGE5_LABELS = [f"{a}–{a+4}" for a in range(40,100,5)] + ["100+"]


class CalibrationError(ValueError):
    """A prespecified calibration or physical constraint was infeasible."""


class PhysicalMortalityError(CalibrationError):
    """The only solution to the mortality equations has a nonpositive rate."""
    def __init__(self,stage,sex,age,balance,zero_background_cells,year=None):
        self.stage,self.sex,self.age,self.year = stage,sex,int(age),year
        self.m_ref,self.mu_e = map(float,balance[:2])
        self.zero_background_cells = int(zero_background_cells)
        place = f"{sex}, age {age}" if year is None else f"{sex}, age {age}, year ending {year}"
        super().__init__(f"{stage}: {place}: m_ref={self.m_ref:.10g}, mu_E={self.mu_e:.10g}")


@dataclass
class Steady:
    parameters: object
    A: float
    pr: float
    rates: np.ndarray
    states: np.ndarray
    diagnostics: np.ndarray
    mortality_balance: np.ndarray
    method: str = "M1"
    A_evaluations: int = 0


@njit(cache=True,nogil=True)
def valid_background(balance):
    m,mu = balance[USED_M],balance[USED_MU]
    return np.isfinite(m) and np.isfinite(mu) and m>=0. and mu>0.


@njit(cache=True,nogil=True)
def end_shares(start, m, mu, lam, h, i, p, A, kappa):
    prob = monthly_probabilities(m,mu,h,lam,i,p,A,NO_EFFECT,kappa=kappa)
    end = run_months(start,prob)
    end /= end.sum()
    return np.array([end[6:].sum(),end[1::2].sum(),end[2:6].sum()+end[8:].sum()]),end


@njit(cache=True,nogil=True)
def residual(rates, start, m, mu, lam, p, A, target, fit_stroke):
    h,i,kappa = rates
    got,_ = end_shares(start,m,mu,lam,h,i,p,A,kappa)
    err = got-target
    return np.array([min(h,err[0]),min(i,err[1]),
                     max(min(kappa,err[2]),kappa-1.) if fit_stroke else kappa-1.])


@njit(cache=True,nogil=True)
def solve_h_at_i(start, m, mu, lam, p, A, kappa, i, e_target):
    got,_ = end_shares(start,m,mu,lam,0.,i,p,A,kappa)
    if got[0]>=e_target:
        return 0.,got[1]
    lo,hi = 0.,.125
    got,_ = end_shares(start,m,mu,lam,hi,i,p,A,kappa)
    while got[0]<e_target and hi<1024.:
        hi *= 2.
        got,_ = end_shares(start,m,mu,lam,hi,i,p,A,kappa)
    if got[0]<e_target:
        return np.nan,np.nan
    for _ in range(50):
        mid = (lo+hi)*.5
        got,_ = end_shares(start,m,mu,lam,mid,i,p,A,kappa)
        if abs(got[0]-e_target)<MOMENT_TOL:
            break
        if got[0]>e_target:
            hi = mid
        else:
            lo = mid
    return mid,got[1]


@njit(cache=True,nogil=True)
def profile_two(start, m, mu, lam, p, A, target, kappa):
    h,d = solve_h_at_i(start,m,mu,lam,p,A,kappa,0.,target[0])
    if d>=target[1]:
        return h,0.
    lo,hi = 0.,.125
    h,d = solve_h_at_i(start,m,mu,lam,p,A,kappa,hi,target[0])
    while d<target[1] and hi<1024.:
        hi *= 2.
        h,d = solve_h_at_i(start,m,mu,lam,p,A,kappa,hi,target[0])
    if not np.isfinite(d) or d<target[1]:
        return np.nan,np.nan
    for _ in range(50):
        mid = (lo+hi)*.5
        h,d = solve_h_at_i(start,m,mu,lam,p,A,kappa,mid,target[0])
        if abs(d-target[1])<MOMENT_TOL:
            break
        if d>target[1]:
            hi = mid
        else:
            lo = mid
    return h,mid


@njit(cache=True,nogil=True)
def fixed_stroke_residual(y,start,m,mu,lam,p,A,target,kappa):
    got,_ = end_shares(start,m,mu,lam,y[0],y[1],p,A,kappa)
    return np.array([min(y[0],got[0]-target[0]),min(y[1],got[1]-target[1])])


@njit(cache=True,nogil=True)
def fit_at_kappa(start,m,mu,lam,p,A,target,kappa,guess):
    """Solve h and i conditional on kappa, with the original profiled bounds."""
    y = guess[:2].copy()
    for _ in range(16):
        err = fixed_stroke_residual(y,start,m,mu,lam,p,A,target,kappa)
        if np.max(np.abs(err))<MOMENT_TOL:
            return y[0],y[1]
        hstep = 1e-6*max(1.,y[0])
        istep = 1e-6*max(1.,y[1])
        j0 = (fixed_stroke_residual(y+np.array([hstep,0.]),start,m,mu,lam,p,A,target,kappa)-err)/hstep
        j1 = (fixed_stroke_residual(y+np.array([0.,istep]),start,m,mu,lam,p,A,target,kappa)-err)/istep
        det = j0[0]*j1[1]-j0[1]*j1[0]
        if abs(det)<1e-12:
            break
        h = max(0.,y[0]-(j1[1]*err[0]-j1[0]*err[1])/det)
        i = max(0.,y[1]-(j0[0]*err[1]-j0[1]*err[0])/det)
        z = np.array([h,i])
        if np.max(np.abs(fixed_stroke_residual(z,start,m,mu,lam,p,A,target,kappa)))>=np.max(np.abs(err)):
            break
        y = z
    return profile_two(start,m,mu,lam,p,A,target,kappa)


@njit(cache=True,nogil=True)
def profile_three(start,m,mu,lam,p,A,target,fit_stroke,guess):
    for k in (1.,0.):
        h,i = fit_at_kappa(start,m,mu,lam,p,A,target,k,guess)
        got,_ = end_shares(start,m,mu,lam,h,i,p,A,k)
        if not fit_stroke or (k==1. and got[2]<=target[2]) or (k==0. and got[2]>=target[2]):
            return np.array([h,i,k])
    lo,hi = 0.,1.
    for _ in range(46):
        k = (lo+hi)*.5
        h,i = fit_at_kappa(start,m,mu,lam,p,A,target,k,guess)
        got,_ = end_shares(start,m,mu,lam,h,i,p,A,k)
        if abs(got[2]-target[2])<MOMENT_TOL:
            break
        if got[2]>target[2]:
            hi = k
        else:
            lo = k
    return np.array([h,i,k])


@njit(cache=True,nogil=True)
def solve_age(start,m,mu,lam,p,A,target,fit_stroke,guess):
    y = guess.copy()
    for _ in range(24):
        err = residual(y,start,m,mu,lam,p,A,target,fit_stroke)
        size = np.max(np.abs(err))
        if size<MOMENT_TOL:
            return y,False
        jac = np.empty((3,3))
        for j in range(3):
            eps = 1e-6*max(1.,y[j])
            if j==2 and y[j]+eps>1.:
                eps *= -1.
            up = y.copy()
            up[j] += eps
            jac[:,j] = (residual(up,start,m,mu,lam,p,A,target,fit_stroke)-err)/eps
        if abs(np.linalg.det(jac))<1e-12:
            break
        delta = np.linalg.solve(jac,err)
        a = 1.
        accepted = False
        for _ in range(12):
            new = np.maximum(y-a*delta,0.)
            new[2] = min(1.,new[2])
            if np.max(np.abs(residual(new,start,m,mu,lam,p,A,target,fit_stroke)))<size:
                y = new
                accepted = True
                break
            a *= .5
        if not accepted:
            break
    return profile_three(start,m,mu,lam,p,A,target,fit_stroke,y),True


@njit(cache=True,nogil=True)
def steady_age_path(m,eligible,dementia,prevalence_s,incidence,age_p,A,fit_stroke,allow_flat_zero):
    n = len(dementia)
    rates = np.empty((2,n,6))
    states = np.empty((2,n,N_STATES))
    info = np.zeros((2,n,8))
    balance = np.empty((2,n,8))
    floored = 0
    for sex in range(2):
        start = independent_start(eligible[sex,0],prevalence_s[sex,0],dementia[0])
        guess = np.array([0.,0.,1.])
        lam = 0.
        for age in range(n):
            states[sex,age] = start
            p = age_p[age]
            if age<n-1:
                lam = incidence[sex,age]/(start[0]+start[1]+p[0]*(start[6]+start[7]))
            terms = mortality_pair(start,lam,p,m[sex,age],allow_flat_zero)
            balance[sex,age] = terms
            floored += int(terms[NONPOSITIVE_FLOOR])
            if not valid_background(terms):
                return rates,states,info,balance,sex,age,floored
            m_ref,mu = terms[USED_M],terms[USED_MU]
            if age<n-1:
                dest = np.array([eligible[sex,age+1],dementia[age+1],prevalence_s[sex,age+1]])
                guess,profiled = solve_age(start,m_ref,mu,lam,p,A,dest,fit_stroke,guess)
                for j in range(3):
                    if guess[j]<MOMENT_TOL:
                        guess[j] = 0.
                if guess[2]>1.-MOMENT_TOL:
                    guess[2] = 1.
                got,start = end_shares(start,m_ref,mu,lam,guess[0],guess[1],p,A,guess[2])
                e,d,s = got-dest
                info[sex,age] = np.array([e,d,1. if guess[0]==0 and e>MOMENT_TOL else 0.,
                                         1. if guess[1]==0 and d>MOMENT_TOL else 0.,1. if profiled else 0.,s,
                                         1. if fit_stroke and guess[2]==0 else 0.,1. if fit_stroke and guess[2]==1 else 0.])
            else:
                info[sex,age,MOMENT_E:MOMENT_D+1] = np.nan
                info[sex,age,MOMENT_S] = np.nan
            rates[sex,age] = np.array([m_ref,mu,lam,guess[0],guess[1],guess[2]])
    return rates,states,info,balance,-1,-1,floored


def at_midyear(arr):
    """Average adjacent exact-age states or rates along the sex-by-age grid."""
    out = arr.copy()
    out[:, :-1] = (arr[:, :-1] + arr[:, 1:]) / 2.
    return out


def standardized_pr(states, population):
    yes_stroke = S_CLASS > 0
    no_stroke = ~yes_stroke
    demented = D_MASK == 1
    counts = states[:,AGES>=60] * population[:,AGES>=60,None]
    numerator = counts[:,:,yes_stroke & demented].sum()
    pd_no_stroke = counts[:,:,no_stroke & demented].sum(axis=2)/counts[:,:,no_stroke].sum(axis=2)
    expected = (pd_no_stroke * counts[:,:,yes_stroke].sum(axis=2)).sum()
    return float(numerator/expected)


def at_A(inputs, parameters, A):
    e = inputs.eligibility(parameters)
    target = inputs.dementia_target(parameters)
    total_strokes = STROKE_SEX_MODIFIERS[:,None]*stroke_incidence_age(parameters.stroke_rate_multipliers)[None,:]
    r,v,diagnostic,balance,bad_sex,bad_age,zero = steady_age_path(
        inputs.historical_mortality,e,target,inputs.stroke_target(parameters),total_strokes,
        parameters.historical_parameters(),A,parameters.align_stroke,parameters.allow_flat_zero_background)
    if bad_sex>=0:
        raise PhysicalMortalityError("D_steady",SEXES[bad_sex],AGES[bad_age],balance[bad_sex,bad_age],zero)
    if not (np.isfinite(r).all() and np.isfinite(v).all() and (r >= 0).all() and (v >= 0).all()):
        raise CalibrationError("Steady-state age calibration failed to find finite nonnegative rates")
    np.testing.assert_allclose(v.sum(axis=2), 1., atol=2e-12, rtol=0)
    err = diagnostic[:,:-1,:2]
    force = r[:,:-1,[H,I0]]
    complementary = np.minimum(force,err)
    if np.max(np.abs(complementary)) > 5e-9 or np.min(err) < -5e-9:
        raise CalibrationError("Steady-state eligibility or dementia residual exceeds numerical tolerance")
    if parameters.align_stroke:
        kappa = r[:,:-1,KAPPA]
        s_err = diagnostic[:,:-1,MOMENT_S]
        bound = np.maximum(np.minimum(kappa,s_err),kappa-1.)
        if np.max(np.abs(bound)) > 5e-9:
            raise CalibrationError("Steady-state stroke prevalence residual exceeds numerical tolerance")
    pr = standardized_pr(at_midyear(v),inputs.calibration_population)
    return Steady(parameters, float(A), pr, r, v, diagnostic, balance)


def calibrate_steady(inputs, parameters, method="M1", *, main=None):
    if method == "M2":
        m1 = main if main is not None else calibrate_steady(inputs, parameters)
        return calibrate_alt(inputs, parameters, m1)
    if method not in ("M1","M3"):
        raise ValueError(f"Invalid steady-state method {method}")
    if method == "M3":
        from trial_calibration import fit_control
    snapshots = {}
    target = parameters.pr_target if method == "M1" else M3_STROKE_D_PR

    def residual(A):
        if A not in snapshots:
            steady = at_A(inputs,parameters,A)
            if method == "M1":
                value = steady.pr
            else:
                _, control, error = fit_control(inputs, steady, CENTER_F)
                if np.max(np.abs(error)) >= 1e-6:
                    raise CalibrationError("M3 nested control calibration failed")
                value = control["prev_with_stroke"]/control["prev_no_stroke"]
            snapshots[A] = (steady, value-target)
        return snapshots[A][1]

    lo, hi = 0., 1.
    f0, f1 = residual(lo), residual(hi)
    while f0*f1 > 0 and hi < 2**20:
        hi *= 2.
        f1 = residual(hi)
    if f0*f1 > 0:
        raise CalibrationError(f"{method} target {target:.6g} not bracketed, "
                               f"value({lo:g})={f0+target:.9g}, value({hi:g})={f1+target:.9g}")
    solution = brentq(residual,lo,hi,xtol=2e-10)
    error = residual(solution)
    out = snapshots[solution][0]
    out.method = method
    out.A_evaluations = len(snapshots)
    if abs(error) >= 2e-8:
        raise CalibrationError(f"{method} steady calibration residual {error:.6g}")
    return out


def stroke_cohort_72(steady):
    ageidx = 72-40
    age_p = steady.parameters.historical_parameters()
    risk = age_p[ageidx,0]
    state = steady.states[:,ageidx]
    new = risk*state[:,6:8].sum(axis=1)/(state[:,0:2].sum(axis=1) + risk*state[:,6:8].sum(axis=1))
    patients = np.zeros((2,N_STATES))
    patients[:,2] = .5*(1-new)  # S=1, D=0
    patients[:,8] = .5*new
    result = {}
    for j in range(5):
        for sex in range(2):
            _,_,l,h,i0,_ = steady.rates[sex,ageidx+j]
            prob = monthly_probabilities(0.,1.,h,l,i0,age_p[ageidx+j],steady.A,NO_EFFECT)
            patients[sex] = run_months(patients[sex],prob)
        if j in (0,4):
            result[j+1] = float(patients[:,D_MASK==1].sum())
    np.testing.assert_allclose(patients.sum(),1.,atol=2e-13)
    return result


def calibrate_alt(inputs, parameters, main):
    """Solve both equations as the prevalence incidence curve changes with A and RR_C."""
    start_A = max(.05, main.A*AFTER_STROKE_1YEAR/stroke_cohort_72(main)[1])

    def residual(log_rate):
        A, rc = np.exp(log_rate)
        model = at_A(inputs,replace(parameters,rr_c=float(rc)),float(A))
        return np.array([stroke_cohort_72(model)[1]-AFTER_STROKE_1YEAR,
                         (model.pr-parameters.pr_target)/10])

    lower, upper = np.log([1e-10,1e-10]), np.log([1e6,1e6])
    fit = least_squares(residual, np.log([start_A, max(parameters.rr_c, .1)]),
                        bounds=(lower,upper), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if np.max(np.abs(residual(fit.x))) > 2e-8:
        raise CalibrationError(f"Alternative calibration target not reached: {residual(fit.x)}")
    A, rc = np.exp(fit.x)
    out = at_A(inputs,replace(parameters,rr_c=float(rc)),float(A))
    out.method = "M2"
    out.A_evaluations = fit.nfev
    return out




N_PROJECTION_FIELDS = 20
assert len(PROJECTION_COLUMNS) == N_PROJECTION_FIELDS


@njit(cache=True,nogil=True)
def summarize_age_stock(stock, tab):
    for s in range(stock.shape[0]):
        for a in range(stock.shape[1]):
            n,dx,st,_ = resident_counts(stock[s,a])
            tab[s,a//5] += np.array([n,dx,st])


@njit(cache=True,nogil=True)
def summarize_eligibility_stock(stock, trace, end):
    counts = np.empty((2, 4))
    for a in range(len(stock)):
        eligibility_stock(stock[a], counts)
        band = a//5
        for e in range(2):
            if end:
                trace[e, band, G_END] += counts[e, 0]
                trace[e, band, G_D_END] += counts[e, 1]
                trace[e, band, G_S_END] += counts[e, 2]
            else:
                trace[e, band, G_START] += counts[e, 0]


@njit(cache=True,nogil=True)
def run_projection(rates,distribution,wpp,wpp_deaths,hazards,age_p,A,effects,fixed,collect,flat_zero,
                   eligibility=None,kappa_by_age=None,equal_eligibility=False,recurrent_fatal_by_sex=None):
    n_years,n_sexes,n_ages = hazards.shape
    out = np.empty((n_years,n_sexes,N_PROJECTION_FIELDS))
    balance = np.empty((n_years,n_sexes,n_ages,8)) if not fixed.shape[0] else np.empty((0,0,0,8))
    older = np.zeros((n_years,n_sexes,2))
    stocks = np.zeros((n_years+1,n_sexes,AGE5,3)) if collect else np.empty((0,n_sexes,AGE5,3))
    detail = np.zeros((n_sexes,AGE5,9)) if collect else np.empty((0,AGE5,9))
    stock = wpp[0,:,:,None]*distribution
    if collect:
        summarize_age_stock(stock,stocks[0])
    n_zero = 0
    for y in range(n_years):
        start = stock.sum(axis=2)
        end = np.empty_like(stock)
        for s in range(n_sexes):
            sums = np.zeros(9)
            eligible_start = stock[s,:,6:].sum()
            eligible_under80_start = stock[s,:40,6:].sum()
            trace = eligibility[y,s] if eligibility is not None else None
            rec_fatal = recurrent_fatal_by_sex[y,s:s+1] if recurrent_fatal_by_sex is not None else None
            if trace is not None:
                summarize_eligibility_stock(stock[s],trace,False)
            for a in range(n_ages):
                state = stock[s,a]
                _,_,lam,h,i0,_ = rates[s,a]
                if fixed.shape[0]:
                    m,mu = fixed[y,s,a]
                else:
                    terms = mortality_pair(state,lam,age_p[a],hazards[y,s,a],flat_zero)
                    balance[y,s,a] = terms
                    n_zero += int(terms[NONPOSITIVE_FLOOR])
                    if not valid_background(terms):
                        return out,balance,older,stocks,detail,y,s,a,n_zero
                    m,mu = terms[USED_M],terms[USED_MU]
                if equal_eligibility:
                    mu = 1.
                if kappa_by_age is None:
                    prob = monthly_probabilities(m,mu,h,lam,i0,age_p[a],A,effects[y,s,a])
                else:
                    prob = monthly_probabilities(m,mu,h,lam,i0,age_p[a],A,effects[y,s,a],
                                                 kappa=kappa_by_age[s,a])
                age = 40.5+a if a<n_ages-1 else 100.
                if collect:
                    end[s,a],stats = run_year_with_counts(state,prob,age,detail[s],trace,rec_fatal)
                else:
                    end[s,a],stats = run_year_with_counts(state,prob,age,eligibility=trace,recurrent_fatal_count=rec_fatal)
                sums += stats
                if a>=20:
                    older[y,s,0] += stats[3]
                    older[y,s,1] += stats[4]-stats[5]
            stock[s,1:] = end[s,:-1]
            stock[s,-1] += end[s,-1]
            stock[s,0] = wpp[y+1,s,0]*distribution[s,0]
            if trace is not None:
                summarize_eligibility_stock(stock[s],trace,True)
            n_end = dx_end = st_end = 0.
            for a in range(n_ages):
                n,dx,st,_ = resident_counts(stock[s,a])
                n_end += n
                dx_end += dx
                st_end += st
            out[y,s] = np.array([start[s].sum(),n_end,sums[0],sums[1],sums[1]+sums[2],
                                 sums[3],dx_end,st_end,sums[4],sums[5],sums[6],sums[7],
                                 wpp[y+1,s].sum(),wpp_deaths[y+1,s].sum(),np.dot(start[s],hazards[y,s]),
                                 sums[8],sums[1]+sums[8],sums[1]+sums[2]+sums[8],
                                 eligible_start,eligible_under80_start])
            if rec_fatal is not None:
                out[y,s,STROKE_DEATHS_INDEX] += rec_fatal[0]
                out[y,s,STROKE_TOTAL_INDEX] += rec_fatal[0]
        if collect:
            summarize_age_stock(stock,stocks[y+1])
    return out,balance,older,stocks,detail,-1,-1,-1,n_zero


@dataclass
class Projection:
    by_sex: np.ndarray
    mortality_balance: np.ndarray | None
    older: np.ndarray
    age_stocks: np.ndarray
    detail: np.ndarray
    eligibility: np.ndarray | None = None
    recurrent_fatal: np.ndarray | None = None

    @property
    def national(self):
        return self.by_sex.sum(axis=1)

    @property
    def reference(self):
        return self.mortality_balance[:,:,:,USED_M:USED_MU+1].copy()

    def frame(self,sex=None):
        data = self.national if sex is None else self.by_sex[:,sex]
        f = pd.DataFrame(data,columns=PROJECTION_COLUMNS)
        f.insert(0,"year",YEARS[1:])
        f["first_stroke_total_proxy"] = f.first_stroke_total
        f["wpp_population_end_relative_difference"] = f.population_end/f.wpp_population-1.
        f["wpp_deaths_relative_difference"] = f.deaths/f.wpp_deaths-1.
        f["death_gap_from_age_sex_stock"] = f.start_population_mortality_hazard_sum-f.wpp_deaths
        f["death_gap_from_monthly_rates_and_state_flows"] = f.deaths-f.start_population_mortality_hazard_sum
        return f


def project(inputs,steady,effects=None,frozen_reference=None,*,detail=False,
            trace_eligibility=False,retain_kappa=False,equal_eligibility=False):
    if effects is None:
        effects = np.broadcast_to(NO_EFFECT,(*inputs.survival_hazard.shape,len(NO_EFFECT))).copy()
    fixed = np.empty((0,2,len(AGES),2)) if frozen_reference is None else frozen_reference
    age_p = steady.parameters.projection_parameters()
    if equal_eligibility:
        if frozen_reference is None:
            raise ValueError("FE requires the mortality reference saved under F0")
        age_p = equal_eligibility_parameters(age_p)
    shape = (len(YEARS)-1,len(SEXES),2,AGE5,len(ELIGIBILITY_COLUMNS))
    eligibility = np.zeros(shape) if trace_eligibility else None
    kappa = steady.rates[:,:,KAPPA].copy() if retain_kappa else None
    rec_fatal = np.zeros(shape[:2]) if steady.parameters.recurrent_fatality else None
    data,balance,old,stocks,counts,y,s,a,zero = run_projection(
        at_midyear(steady.rates),at_midyear(steady.states),inputs.future_population,inputs.future_deaths,
        inputs.survival_hazard,age_p,steady.A,effects,fixed,
        detail,steady.parameters.allow_flat_zero_background,eligibility,kappa,equal_eligibility,rec_fatal)
    if y>=0:
        raise PhysicalMortalityError("F0",SEXES[s],AGES[a],balance[y,s,a],zero,int(YEARS[y+1]))
    if not (np.isfinite(data).all() and (data>=0.).all() and np.isfinite(old).all()):
        raise CalibrationError("Nonfinite or invalid national projection")
    starts,ends,deaths = data[:,:,0],data[:,:,1],data[:,:,2]
    np.testing.assert_allclose(starts+inputs.future_population[1:,:,0]-ends,deaths,atol=2e-5,rtol=2e-10)
    np.testing.assert_allclose(starts[1:],ends[:-1],atol=1e-5,rtol=1e-12)
    return Projection(data,balance if frozen_reference is None else None,old,stocks,counts,eligibility,rec_fatal)


def diagnostic_row(metric,val,ref=np.nan,group="all",unit="proportion",scope=""):
    return dict(metric=metric,group=group,estimate=val,reference_value=ref,difference=val-ref,
                relative_difference=val/ref-1. if ref>0. else np.nan,unit=unit,reference_or_definition=scope)


def baseline_counts(inputs,steady):
    return at_midyear(steady.states)*inputs.future_population[0,:,:,None]



def steady_checks(inputs,steady,projection):
    W = inputs.future_population[0]
    counts = baseline_counts(inputs,steady)
    bands = np.digitize(AGES,[50,60,70,80])
    labels = ("40–49","50–59","60–69","70–79","80+")
    p = steady.parameters
    stroke = counts[:,:,S_CLASS>0].sum(axis=2)
    tu_expected = W*STROKE_PREV_SEX[:,None]*STROKE_PREVALENCE[bands]
    post72 = stroke_cohort_72(steady)
    row = diagnostic_row
    data = projection.national
    dx,py = projection.older[0].sum(axis=0)
    gap = np.abs(data[:,ENDPOINT["population_end"]]/data[:,ENDPOINT["wpp_population"]]-1.)
    tests = [
        row("A_recent_dementia_multiplier",steady.A,unit="ratio"),
        row("RR_C_prior_dementia_multiplier",p.rr_c,unit="ratio"),
        row("stroke_dementia_standardized_PR",steady.pr,p.pr_target,group="60+",unit="ratio"),
        row("stroke_survivor_count",stroke.sum(),tu_expected.sum(),group="40+",unit="people",
            scope=f"Tu published age bands times sex-specific ratios and WPP {YEARS[0]} population"),
        row("stroke_survivor_count_external_18_2m",stroke.sum(),18_200_000,group="40+",unit="people"),
        row("stroke_survivor_count_external_17_8m",stroke.sum(),17_800_000,group="40+",unit="people"),
        row("stroke_survivor_count",stroke[:,AGES<=79].sum(),tu_expected[:,AGES<=79].sum(),
            group="40–79",unit="people"),
        row("stroke_survivors_with_dementia",counts[:,:,(S_CLASS>0)&(D_MASK==1)].sum(),4_350_000,
            group="40+",unit="people"),
        row("people_with_dementia",counts[:,AGES>=60][:,:,D_MASK==1].sum(),21_070_000,group="60+",unit="people"),
        row("poststroke_dementia_no_death",post72[1],AFTER_STROKE_1YEAR,group="72_start_1_year"),
        row("poststroke_dementia_no_death",post72[5],AFTER_STROKE_5YEAR,group="72_start_5_years"),
        row("dementia_incidence_per_1000",1000*dx/py,9.87,group="60+",unit="per 1000 PY"),
        row("dementia_incidence_case_count",dx,group="60+",unit="people"),
        row("dementia_free_person_years",py,group="60+",unit="PY"),
        row("first_stroke_total",data[0,ENDPOINT["first_stroke_total"]],3_400_000,group=f"{YEARS[0]}/{YEARS[1]%100:02d}",unit="people"),
        row("stroke_deaths",data[0,ENDPOINT["stroke_deaths"]],2_300_000,group=f"{YEARS[0]}/{YEARS[1]%100:02d}",unit="people",
            scope="fatal first stroke versus all stroke deaths"),
        row("max_wpp_population_absolute_relative_difference",gap.max(),.005,group=f"{YEARS[1]}–{YEARS[-1]}"),
        row("wpp_survival_ratio_above_one",int(np.sum(inputs.survival_ratio>1.)),0,group="prediction",
            unit="sex-age-year cells"),
    ]
    for name,k in (("h_clipped",H_CLIP),("i0_clipped",I_CLIP)):
        for group,select in (("40–84",AGES<85),("40–100",AGES>=40)):
            tests.append(row(name,int(steady.diagnostics[:,select,k].sum()),0,group=group,unit="sex-age cells"))
    cl = np.any(steady.diagnostics[:,AGES<85,H_CLIP:I_CLIP+1].astype(bool),axis=2)
    tests.append(row("any_rate_clipped",int(cl.sum()),0,group="40–84",unit="sex-age cells"))
    for scope,balance in (("historical",steady.mortality_balance),("projection",projection.mortality_balance)):
        m = balance[...,RAW_M]
        mu = balance[...,RAW_MU]
        invalid = (m<=0.) | (mu<=0.) | ~np.isfinite(mu)
        tests.extend([row("mu_e_min",mu.min(),group=scope,unit="ratio"),
                      row("mu_e_max",mu.max(),group=scope,unit="ratio"),
                      row("nonpositive_m_ref_or_mu_e",int(invalid.sum()),0,group=scope,unit="cells")])
    for age,s in zip(STROKE_AGES,p.s_at(STROKE_AGES)):
        tests.append(row("nonfatal_fraction_at_anchor",s,group=str(age)))
    for k,flag in ((0,K_LOW),(1,K_HIGH)):
        flagged = np.argwhere(steady.diagnostics[:,:,flag]>0)
        tests.append(row("kappa_boundary_count",len(flagged),group=str(k),unit="sex-age cells"))
        tests.extend(row("kappa_boundary",float(k),group=f"{SEXES[sex]} {AGES[a]}",
                         unit="proportion",scope="steady-state transition at stated age") for sex,a in flagged)
    for j,label in enumerate(labels):
        use = bands==j
        tests.append(row("stroke_prevalence",stroke[:,use].sum()/W[:,use].sum(),STROKE_PREVALENCE[j],
                         group=label,scope=f"July {YEARS[0]} model versus Tu reported pooled sample percentages"))
    for year in (2030,2040,2050):
        stock = projection.age_stocks[year-int(YEARS[0])].sum(axis=0)
        for j,label in enumerate(labels):
            group = stock[j*2:(j+1)*2] if j<4 else stock[8:]
            tests.append(row(f"stroke_prevalence_{year}",group[:,2].sum()/group[:,0].sum(),STROKE_PREVALENCE[j],
                             group=label,scope="F0 July stock"))
    return tests
