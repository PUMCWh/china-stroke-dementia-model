"""Calculate lifetime health and survival for synthetic cohorts."""
import numpy as np
from numba import njit

from model_inputs import AGES, SEXES
from scenarios import effects_for
from state_model import (AGE5, BECOME_ELIGIBLE, DEATH, DEMENTIA, D_MASK, E_MASK,
                         FIRST, FIRST_FATAL, FIRST_RETURN, MU, S_CLASS, STAY,
                         YEARSCALE, condition_counts, equal_eligibility_parameters,
                         monthly_probabilities, mortality_factors, resident_counts, run_year_with_counts)

START_AGES = (40,60)
SEX_GROUPS = (*SEXES,"both_1_to_1")
LIFE_FIELDS = (
    "life_expectancy_at_40","dementia_free_life_expectancy","stroke_and_dementia_free_life_expectancy",
    "years_with_dementia","dementia_lifetime_risk_through_100","first_stroke_lifetime_risk_through_100",
    "mean_age_incident_dementia","baseline_dementia_fraction","baseline_prior_stroke_fraction",
    "incident_dementia_fraction","first_stroke_fatal_fraction","survivors_at_100",
    "probability_weighted_tail_years","years_with_stroke_history_without_dementia",
    "years_with_stroke_or_dementia","stroke_or_dementia_lifetime_risk_through_100",
    "mean_age_at_first_stroke_or_dementia",
)

LIFE_WEIGHTS = np.array([[1.,0.],[0.,1.],[.5,.5]])


@njit(cache=True,nogil=True)
def healthy_exit_year(start,p,age):
    """Count the first disease exit from S=0,D=0 before background death."""
    e0,e1 = start[0],start[6]
    exit0 = p[0,FIRST]+p[0,FIRST_FATAL]+p[0,DEMENTIA]
    exit1 = p[6,FIRST]+p[6,FIRST_FATAL]+p[6,DEMENTIA]
    stay0 = p[0,STAY]+p[0,FIRST_RETURN]
    stay1 = p[6,STAY]+p[6,FIRST_RETURN]
    count = age_sum = bg_deaths = 0.
    for month in range(12):
        events = e0*exit0+e1*exit1
        count += events
        age_sum += events*(age+(month+.5)*YEARSCALE)
        bg_deaths += e0*p[0,DEATH]+e1*p[6,DEATH]
        e0,e1 = e0*stay0,e1*stay1+e0*p[0,BECOME_ELIGIBLE]
    return count,age_sum,bg_deaths,e0+e1


@njit(cache=True,nogil=True)
def extended_lifetime_path(rates,start,age_p,A,effects,start_index,retain_kappa):
    flow = np.zeros((2,9))
    tail = np.empty((2,6))
    union = np.zeros((2,2))
    stroke_only = np.zeros(2)
    for sex in range(2):
        state = start[sex].copy()
        detail = np.zeros((AGE5,9))
        for a in range(start_index,rates.shape[1]-1):
            m,mu,l,h,i,k = rates[sex,a]
            prob = monthly_probabilities(m,mu,h,l,i,age_p[a],A,effects[sex,a],
                                         kappa=k if retain_kappa else 1.)
            age = a+40.
            exits,ages,bg,remaining = healthy_exit_year(state,prob,age)
            if abs(state[0]+state[6]-exits-bg-remaining)>5e-13:
                raise ValueError("Unbalanced disease-free lifetime flows")
            state,stats = run_year_with_counts(state,prob,age,detail)
            if abs(state[0]+state[6]-remaining)>5e-13:
                raise ValueError("Inconsistent survivors in the two disease-free states")
            flow[sex] += stats
            union[sex,0] += exits
            union[sex,1] += ages
        stroke_only[sex] = detail[:,2].sum()
        # The 100+ tail follows the original lifetime approximation.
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
            death[j] = background+fatal
        remain = n/np.dot(state,death)
        tail[sex] = np.array([n,remain,n*remain,nd*remain,healthy*remain,
                              condition_counts(state)[1]*remain])
    return flow,tail,union,stroke_only


def lifetime_rows_at_age(rates,start,p,A,fx,a,retain_kappa,weights):
    d0 = start[:,D_MASK==1].sum(axis=1)
    s0 = start[:,S_CLASS>0].sum(axis=1)
    u0 = start[:,(D_MASK==1)|(S_CLASS>0)].sum(axis=1)
    f,t,u,stroke_py = extended_lifetime_path(rates,start,p,A,fx,a,retain_kappa)
    np.testing.assert_allclose(f[:,0]+t[:,0],1.,atol=5e-13)
    for sex,w in zip(SEX_GROUPS,weights):
        m,tail,exit = w@f,w@t,w@u
        life = m[4]+tail[2]
        with_dementia = m[5]+tail[3]
        df = m[6]+tail[4]
        new_d = m[3]
        values = (life,life-with_dementia,df,with_dementia,w@d0+new_d,m[1]+m[8],m[7]/new_d,
                  w@d0,w@s0,new_d,m[8],tail[0],tail[2],
                  w@stroke_py+tail[5],life-df,w@u0+exit[0],exit[1]/exit[0])
        yield {"sex":sex,**dict(zip(LIFE_FIELDS,values))}


def extended_lifetime(inputs,steady,trials,scenarios,*,start_ages=START_AGES,age_fit=None,gradient_fit=None,
                      lipid_usage=None,lipid_hazards=None,retain_kappa=False,
                      by_initial_eligibility=False):
    rows = []
    age_p = steady.parameters.historical_parameters()
    for s in scenarios:
        fit = gradient_fit if s=="F1n" else age_fit
        fx = effects_for(inputs,steady.parameters,s,trials,fit,lifetime=True,
                         lipid_usage=lipid_usage,lipid_hazards=lipid_hazards)[0]
        rates,p = steady.rates,age_p
        if s=="FE":
            rates = rates.copy()
            rates[:,:,MU] = 1.
            p = equal_eligibility_parameters(p)
        for age in start_ages:
            a = age-int(AGES[0])
            start = steady.states[:,a]
            index = dict(start_age=age,scenario=s)
            if by_initial_eligibility:
                for group in (0,1):
                    masked = np.where(E_MASK==group,start,0.)
                    mass = masked.sum(axis=1)
                    assert np.all(mass>0.)
                    weights = LIFE_WEIGHTS.copy()
                    weights[-1] = .5*mass/(.5*mass.sum())
                    shares = (*mass,.5*mass.sum())
                    conditioned = masked/mass[:,None]
                    computed = lifetime_rows_at_age(rates,conditioned,p,steady.A,fx,a,retain_kappa,weights)
                    for row,share in zip(computed,shares,strict=True):
                        rows.append(dict(**index,**row,initial_eligibility=group,baseline_stratum_fraction=share))
            else:
                for row in lifetime_rows_at_age(rates,start,p,steady.A,fx,a,retain_kappa,LIFE_WEIGHTS):
                    rows.append(dict(**index,**row))
    return rows
