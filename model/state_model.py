"""Implement monthly transitions and event accounting."""
import math

import numpy as np
from numba import njit

N_STATES = 12
YEARSCALE = 1.0 / 12.0
E_MASK = np.repeat([0,1], 6).astype(np.int64)
S_CLASS = np.tile(np.repeat([0,1,2], 2), 2).astype(np.int64)
D_MASK = np.tile([0,1], 6).astype(np.int64)
# An effect vector contains the BP stroke, direct dementia and death factors,
# the lipid recurrence and first-stroke factors, and its two direct dementia factors.
NO_EFFECT = np.ones(7, dtype=np.float64)
DEATH, BECOME_ELIGIBLE, FIRST, RECURRENT, BECOME_PRIOR, DEMENTIA, FIRST_FATAL, FIRST_RETURN, STAY = range(9)
RECURRENT_FATAL = 9
M, MU, LAMBDA0, H, I0, KAPPA = range(6)
RAW_M, RAW_MU, USED_M, USED_MU, FATAL_H, Z0, Z1, NONPOSITIVE_FLOOR = range(8)
AGE5 = 13

ELIGIBILITY_COLUMNS = (
    "population_start", "population_end", "person_years", "first_stroke_total",
    "stroke_deaths", "deaths", "incident_dementia", "incident_dementia_with_stroke_history",
    "dementia_end", "stroke_survivors_end", "dementia_person_years",
    "stroke_history_without_dementia_person_years",
)
(G_START, G_END, G_PERSON_YEARS, G_FIRST, G_STROKE_DEATHS, G_DEATHS, G_DEMENTIA,
 G_DEMENTIA_WITH_STROKE, G_D_END, G_S_END, G_D_PERSON_YEARS,
 G_STROKE_HISTORY_NO_D_PERSON_YEARS) = range(len(ELIGIBILITY_COLUMNS))


@njit(cache=True, nogil=True)
def mortality_factors(parameters, mu_e=1.):
    mrr_s, mrr_d = parameters[2], parameters[3]
    factors = np.empty(N_STATES)
    for j in range(N_STATES):
        factors[j] = ((mu_e if E_MASK[j] else 1.) * (mrr_s if S_CLASS[j] else 1.) *
                      (mrr_d if D_MASK[j] else 1.))
    return factors


@njit(cache=True, nogil=True)
def first_fatal_rate(state, lambda0, parameters):
    """Instantaneous first-stroke mortality per person in the starting cell."""
    no_stroke_weight = state[0]+state[1] + parameters[0]*(state[6]+state[7])
    return lambda0 * (1.-parameters[7]) * no_stroke_weight / state.sum()


@njit(cache=True, nogil=True)
def mortality_pair(state, lambda0, parameters, total_hazard, allow_flat_zero):
    """Solve the all-population and E total mortality equations algebraically."""
    n = state.sum()
    weighted = state*mortality_factors(parameters)
    z0,z1 = weighted[:6].sum()/n,weighted[6:].sum()/n
    first_fatal = lambda0*(1.-parameters[7])
    f = first_fatal_rate(state,lambda0,parameters)
    if len(parameters)>8:
        f += parameters[6]*parameters[8]*(state[2:6].sum()+state[8:12].sum())/n
    target,rr_es = parameters[1],parameters[0]
    m = (total_hazard-f+(rr_es-target)*first_fatal*z1)/(z0+target*z1)
    e_rate = target*m+(target-rr_es)*first_fatal
    mu = e_rate/m if m!=0. else np.nan
    zero = allow_flat_zero and m<=0.
    return np.array([m,mu,0. if zero else m,1. if zero else mu,f,z0,z1,1. if zero else 0.])


@njit(cache=True, nogil=True)
def monthly_probabilities(m_ref, mu_e, h, lambda0, i0, parameters, A, effects, q=1., kappa=1.):
    """Build one-jump competing probabilities for a month."""
    rr_es, _, mrr_s, mrr_d, rr_ed, rr_c, rho, survival = parameters[:8]
    bp_stroke, bp_dementia, bp_death, lipid_rec, lipid_first, lipid_d_after, lipid_d_none = effects
    fatal_recurrence = len(parameters)>8
    p = np.empty((N_STATES, 10 if fatal_recurrence else 9))
    for j in range(N_STATES):
        e, s, d = E_MASK[j], S_CLASS[j], D_MASK[j]
        bps = bp_stroke if e else 1.
        p[j,DEATH] = (m_ref * (mu_e if e else 1.) * (mrr_s if s else 1.) *
                      (mrr_d if d else 1.) * (bp_death if e and not d else 1.))
        p[j,BECOME_ELIGIBLE] = h if not e else 0.
        first_rate = lambda0 * (rr_es if e else 1.) * bps * lipid_first * q if not s else 0.
        p[j,FIRST] = first_rate * survival * kappa
        p[j,FIRST_FATAL] = first_rate * (1.-survival)
        p[j,FIRST_RETURN] = first_rate * survival * (1.-kappa)
        p[j,RECURRENT] = rho * bps * lipid_rec * q if s else 0.
        if fatal_recurrence:
            p[j,RECURRENT_FATAL] = p[j,RECURRENT]*parameters[8]
            p[j,RECURRENT] *= 1.-parameters[8]
        p[j,BECOME_PRIOR] = 1. if s == 1 else 0.
        after_stroke = A if s == 1 else rr_c if s == 2 else 1.
        p[j,DEMENTIA] = (i0 * (rr_ed*bp_dementia if e else 1.) * after_stroke *
                          (lipid_d_after if s else lipid_d_none)) if not d else 0.
        total = 0.
        for k in range(STAY):
            total += p[j,k]
        if fatal_recurrence:
            total += p[j,RECURRENT_FATAL]
        factor = -math.expm1(-total*YEARSCALE)/total if total else YEARSCALE
        if fatal_recurrence:
            p[j,RECURRENT_FATAL] *= factor
        for k in range(STAY):
            p[j,k] *= factor
        p[j,STAY] = math.exp(-total*YEARSCALE)
    return p


@njit(cache=True, nogil=True)
def advance_month(state, p, dest):
    """Advance all states and count deaths, first strokes, recurrences and new dementias."""
    dest[:] = 0.
    death = first = recurrence = dementia = fatal = 0.
    for j in range(N_STATES):
        n = state[j]
        if n == 0.:
            continue
        e, s, d = E_MASK[j], S_CLASS[j], D_MASK[j]
        base = e*6
        f, r, dem = n*p[j,FIRST], n*p[j,RECURRENT], n*p[j,DEMENTIA]
        stroke_death = n*p[j,FIRST_FATAL]
        death += n*p[j,DEATH] + stroke_death
        if p.shape[1]>RECURRENT_FATAL:
            death += n*p[j,RECURRENT_FATAL]
        fatal += stroke_death
        first += f+n*p[j,FIRST_RETURN]
        recurrence += r
        dementia += dem
        dest[j] += n*(p[j,STAY]+p[j,FIRST_RETURN])
        if not e:
            dest[j+6] += n*p[j,BECOME_ELIGIBLE]
        dest[base+2+d] += f+r
        if s == 1:
            dest[base+4+d] += n*p[j,BECOME_PRIOR]
        if not d:
            dest[j+1] += dem
    return death, first, recurrence, dementia, fatal


@njit(cache=True, nogil=True)
def fatal_recurrences(state,p):
    fatal = 0.
    if p.shape[1]>RECURRENT_FATAL:
        for j in range(N_STATES):
            fatal += state[j]*p[j,RECURRENT_FATAL]
    return fatal


@njit(cache=True, nogil=True)
def advance_no_stroke_flag(state, p, dest):
    """Move the subgroup with no in-trial stroke and return newly flagged people."""
    dest[:] = 0.
    new_stroke = 0.
    for j in range(N_STATES):
        n = state[j]
        if n == 0.:
            continue
        e, s, d = E_MASK[j], S_CLASS[j], D_MASK[j]
        new_stroke += n*(p[j,FIRST]+p[j,FIRST_FATAL]+p[j,FIRST_RETURN]+p[j,RECURRENT])
        if p.shape[1]>RECURRENT_FATAL:
            new_stroke += n*p[j,RECURRENT_FATAL]
        dest[j] += n*p[j,STAY]
        if not e:
            dest[j+6] += n*p[j,BECOME_ELIGIBLE]
        if s == 1:
            dest[e*6+4+d] += n*p[j,BECOME_PRIOR]
        if not d:
            dest[j+1] += n*p[j,DEMENTIA]
    return new_stroke


@njit(cache=True, nogil=True)
def independent_start(e, stroke, dementia):
    probs = np.zeros(N_STATES)
    for j in range(N_STATES):
        s = S_CLASS[j]
        if s != 1:
            probs[j] = (e if E_MASK[j] else 1-e) * (stroke if s == 2 else 1-stroke) * (dementia if D_MASK[j] else 1-dementia)
    return probs


@njit(cache=True, nogil=True)
def run_months(start, p, months=12):
    state = start.copy()
    dest = np.empty(N_STATES)
    for _ in range(months):
        advance_month(state, p, dest)
        state, dest = dest, state
    return state


@njit(cache=True, nogil=True)
def resident_counts(state):
    """Return total, dementia, stroke and stroke-free dementia-free population."""
    total = dementia = stroke = healthy = 0.
    for j in range(N_STATES):
        n = state[j]
        total += n
        if D_MASK[j]:
            dementia += n
        if S_CLASS[j]:
            stroke += n
        elif not D_MASK[j]:
            healthy += n
    return total, dementia, stroke, healthy


@njit(cache=True, nogil=True)
def condition_counts(state):
    eligible = stroke_only = dementia_only = both = 0.
    for j in range(N_STATES):
        n = state[j]
        if E_MASK[j]:
            eligible += n
        if S_CLASS[j]:
            if D_MASK[j]:
                both += n
            else:
                stroke_only += n
        elif D_MASK[j]:
            dementia_only += n
    return np.array([eligible,stroke_only,dementia_only,both])


def equal_eligibility_parameters(age_parameters):
    rates = age_parameters.copy()
    rates[:, 0] = 1.  # RR_ES
    rates[:, 4] = 1.  # RR_ED
    return rates


@njit(cache=True, nogil=True)
def eligibility_stock(state, counts):
    """Count residents, dementia, stroke history, and stroke history without dementia."""
    counts[:, :] = 0.
    for j in range(N_STATES):
        eligible, prior, dementia = E_MASK[j], S_CLASS[j] > 0, D_MASK[j] == 1
        n = state[j]
        counts[eligible, 0] += n
        if dementia:
            counts[eligible, 1] += n
        if prior:
            counts[eligible, 2] += n
            if not dementia:
                counts[eligible, 3] += n


@njit(cache=True, nogil=True)
def count_eligibility_events(state, p, counts):
    """Attribute each flow to the state at the start of its one-jump interval."""
    for j in range(N_STATES):
        eligible = E_MASK[j]
        n = state[j]
        fatal = n*p[j, FIRST_FATAL]
        dementia = n*p[j, DEMENTIA]
        counts[eligible, G_DEATHS] += n*p[j, DEATH] + fatal
        counts[eligible, G_STROKE_DEATHS] += fatal
        if p.shape[1]>RECURRENT_FATAL:
            recurrent_fatal = n*p[j,RECURRENT_FATAL]
            counts[eligible, G_DEATHS] += recurrent_fatal
            counts[eligible, G_STROKE_DEATHS] += recurrent_fatal
        counts[eligible, G_FIRST] += n*p[j, FIRST] + n*p[j, FIRST_RETURN] + fatal
        counts[eligible, G_DEMENTIA] += dementia
        if S_CLASS[j] > 0:
            counts[eligible, G_DEMENTIA_WITH_STROKE] += dementia


@njit(cache=True, nogil=True)
def run_year_with_counts(start, p, age, detail=None, eligibility=None, recurrent_fatal_count=None):
    """Advance one same-age year and accumulate events and trapezoidal person-years."""
    state = start.copy()
    dest = np.empty(N_STATES)
    results = np.zeros(9)
    total0, dementia0, _, healthy0 = resident_counts(state)
    if detail is not None:
        condition0 = condition_counts(state)
    if eligibility is not None:
        stock0 = np.empty((2, 4))
        stock1 = np.empty((2, 4))
        eligibility_stock(state, stock0)
    for month in range(12):
        d, first, rec, dem, fatal = advance_month(state, p, dest)
        recurrent_fatal = fatal_recurrences(state,p) if p.shape[1]>RECURRENT_FATAL else 0.
        if recurrent_fatal_count is not None:
            recurrent_fatal_count[0] += recurrent_fatal
        total1, dementia1, _, healthy1 = resident_counts(dest)
        results[0] += d
        results[1] += first
        results[2] += rec
        results[3] += dem
        results[4] += (total0+total1)*YEARSCALE/2
        results[5] += (dementia0+dementia1)*YEARSCALE/2
        results[6] += (healthy0+healthy1)*YEARSCALE/2
        onset_age = age+(month+.5)*YEARSCALE if age < 100 else 100.
        results[7] += dem*onset_age
        results[8] += fatal
        if detail is not None:
            band = min(12,(int(onset_age)-40)//5)
            condition1 = condition_counts(dest)
            detail[band,0] += (total0+total1)*YEARSCALE/2
            detail[band,1:5] += (condition0+condition1)*YEARSCALE/2
            detail[band,5:] += np.array([d,fatal+recurrent_fatal,first+fatal,dem])
            condition0 = condition1
        if eligibility is not None:
            band = min(12, (int(onset_age)-40)//5)
            counts = eligibility[:, band, :]
            count_eligibility_events(state, p, counts)
            eligibility_stock(dest, stock1)
            for e in range(2):
                counts[e, G_PERSON_YEARS] += (stock0[e, 0]+stock1[e, 0])*YEARSCALE/2
                counts[e, G_D_PERSON_YEARS] += (stock0[e, 1]+stock1[e, 1])*YEARSCALE/2
                counts[e, G_STROKE_HISTORY_NO_D_PERSON_YEARS] += (stock0[e, 3]+stock1[e, 3])*YEARSCALE/2
            stock0, stock1 = stock1, stock0
        total0, dementia0, healthy0 = total1, dementia1, healthy1
        state, dest = dest, state
    return state, results
