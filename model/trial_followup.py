"""Estimate age-gradient effects and simulate trial follow-up."""
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from state_model import (ELIGIBILITY_COLUMNS, G_DEMENTIA, G_DEMENTIA_WITH_STROKE, N_STATES,
                         advance_month, advance_no_stroke_flag, count_eligibility_events,
                         fatal_recurrences, monthly_probabilities, resident_counts)
from trial_calibration import (TRIAL_TOLERANCE, initial_trial, positive_fit, trial_outcomes)

GRADIENT_BOUNDS = (np.array([.1,.1,.1,.5,.5,.3]),np.array([3.,3.,3.,1.3,1.3,3.]))
GRADIENT_FACTORS = ("theta_d_lt65", "theta_d_65_74", "theta_d_ge75", "delta_lt60",
                    "delta_ge60", "gamma")
GRADIENT_EQUATIONS = ("dementia_rr_lt65", "dementia_rr_65_74", "dementia_rr_ge75",
                      "dementia_rr_overall", "death_rr_lt60", "death_rr_ge60")
TRIAL_FIELDS = ("incident_dementia_risk", "incident_dementia_with_stroke_history_risk",
                "survivor_dementia_prevalence", "death_risk", "ever_stroke_risk")
TRIAL_MONTHS = (48, 84, 120, 180, 300)


@dataclass
class GradientFit:
    factors: np.ndarray
    actual: np.ndarray
    residuals: np.ndarray
    bounds: tuple

    @property
    def estimated(self):
        return np.isfinite(self.residuals).all() and np.max(np.abs(self.residuals)) < TRIAL_TOLERANCE

    @property
    def effects(self):
        return self.factors[:5]

    def active_bounds(self):
        lo,hi = self.bounds
        at_bound = np.isclose(self.factors,lo,rtol=0.,atol=1e-7) | np.isclose(self.factors,hi,rtol=0.,atol=1e-7)
        return [f"{name}={value:.8g}" for name, value, active in zip(
            GRADIENT_FACTORS, self.factors, at_bound) if active]

    def record(self):
        row = dict(zip(GRADIENT_FACTORS, self.factors))
        row.update(zip(GRADIENT_EQUATIONS, self.actual))
        row.update({f"residual_{name}": r for name, r in zip(GRADIENT_EQUATIONS, self.residuals)})
        return row


def fit_age_gradient(inputs, steady, fit, *, bounds=None):
    if bounds is None:
        bounds = GRADIENT_BOUNDS
    entry = initial_trial(inputs, fit.f, steady.parameters)
    control = fit.control
    # The age-specific trial evaluator applies hr_ge80. Set it to the common >=60 HR.
    targets = replace(fit.targets, hr_ge80=fit.targets.hr_ge60)
    age_ratios = targets.age_rr
    scale = np.r_[age_ratios, targets.dementia_rr, targets.death_rr]

    def actual(factors):
        arm = trial_outcomes(inputs, steady, entry, fit.control_parameters,
                             factors[:5], targets=targets, age_specific=True)
        return np.r_[arm["prevalence_by_age"]/control["prevalence_by_age"],
                     arm["prevalence"]/control["prevalence"], arm["death"]/control["death"]]

    def residual(factors):
        expected = np.r_[factors[5]*age_ratios, targets.dementia_rr, targets.death_rr]
        return actual(factors) - expected

    theta, dl, dg = fit.intervention_parameters
    start = np.array([theta, theta, theta, dl, dg, 1.])
    factors, residuals = positive_fit(residual, start, scale, bounds=bounds)
    return GradientFit(factors, actual(factors), residuals, bounds)


@njit(cache=True, nogil=True)
def follow_up(ages, entry, rates, age_parameters, A, control, hr, theta, delta, months,
              exponents=None, stroke_events_at_checkpoint=None):
    """Summarize the same fixed-entry-age arms as trial_48 at several checkpoints."""
    snapshots = np.zeros((len(months), 6))
    for j in range(len(ages)):
        age = ages[j]
        group = int(age >= 60)
        fx = np.array([hr[group], theta, delta[group], 1., 1., 1., 1.])
        for sex in range(2):
            state = entry[j, sex].copy()
            unflagged = state.copy()
            temp = np.empty(N_STATES)
            temp_unflagged = np.empty(N_STATES)
            counts = np.zeros((2, len(ELIGIBILITY_COLUMNS)))
            deaths = ever_stroke = stroke_events = 0.
            month, checkpoint = 0, 0
            while month < months[-1]:
                a = min(age + month//12, 100) - 40
                m, mu, lam, h, i0, _ = rates[sex, a]
                prob = monthly_probabilities(control[group]*m, mu, h, lam, control[2]*i0,
                                             age_parameters[a], A, fx, control[3])
                for _ in range(12):
                    step = prob
                    if exponents is not None and exponents[month]!=1.:
                        scaled = fx.copy()
                        scaled[:3] **= exponents[month]
                        step = monthly_probabilities(control[group]*m, mu, h, lam, control[2]*i0,
                                                     age_parameters[a], A, scaled, control[3])
                    count_eligibility_events(state, step, counts)
                    d, first, recurrent, _, fatal = advance_month(state, step, temp)
                    ever_stroke += advance_no_stroke_flag(unflagged, step, temp_unflagged)
                    if stroke_events_at_checkpoint is not None:
                        stroke_events += first+recurrent+fatal+fatal_recurrences(state,step)
                    deaths += d
                    state, temp = temp, state
                    unflagged, temp_unflagged = temp_unflagged, unflagged
                    month += 1
                    if month == months[checkpoint]:
                        alive, dementia, _, _ = resident_counts(state)
                        snapshots[checkpoint, 0] += counts[1, G_DEMENTIA]
                        snapshots[checkpoint, 1] += counts[1, G_DEMENTIA_WITH_STROKE]
                        snapshots[checkpoint, 2] += dementia
                        snapshots[checkpoint, 3] += deaths
                        snapshots[checkpoint, 4] += ever_stroke
                        snapshots[checkpoint, 5] += alive
                        if stroke_events_at_checkpoint is not None:
                            stroke_events_at_checkpoint[checkpoint] += stroke_events
                        checkpoint += 1
                        if checkpoint == len(months):
                            break
    return snapshots


def trial_rows(inputs, steady, fit, rate_set, months=TRIAL_MONTHS):
    entry = initial_trial(inputs, fit.f, steady.parameters)
    n = entry.sum()
    control = fit.control_parameters if rate_set == "T" else np.ones(4)
    months = np.asarray(months)
    assert np.all(np.diff(months) > 0) and months[0] > 0
    args = (inputs.trial_entry_ages, entry, steady.rates, steady.parameters.historical_parameters(),
            steady.A, control)
    theta, *delta = fit.intervention_parameters
    hr = np.array([fit.targets.hr_lt60, fit.targets.hr_ge60])
    arms = [follow_up(*args, np.ones(2), 1., np.ones(2), months),
            follow_up(*args, hr, theta, np.asarray(delta), months)]
    ratios = []
    for arm in arms:
        np.testing.assert_allclose(arm[:, 3]+arm[:, 5], n, rtol=3e-13)
        assert np.all(arm[:, 1] <= arm[:, 0]) and np.all(arm[:, 4] <= n)
        values = arm[:, :len(TRIAL_FIELDS)].copy() / n
        values[:, 2] = arm[:, 2] / arm[:, 5]
        ratios.append(values)
    rows = []
    for month, c, t in zip(months, *ratios):
        row = dict(f=fit.f, rate_set=rate_set, months=int(month))
        for name, a, b in zip(TRIAL_FIELDS, c, t):
            row.update({f"control_{name}": a, f"intervention_{name}": b, f"{name}_rr": b/a})
        rows.append(row)
    return rows
