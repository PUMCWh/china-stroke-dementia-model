"""Apply the seven-year blood pressure trajectory to the CRHCP cohort."""
import numpy as np

from model_inputs import POSTTRIAL_W
from trial_calibration import initial_trial
from trial_followup import follow_up

TRIAL_BENCHMARKS = dict(
    trial_control_dementia_prevalence_84=.1055,
    trial_intervention_dementia_prevalence_84=.0885,
    trial_dementia_adjusted_rr_84=.85,
    trial_dementia_adjusted_rr_84_ci_low=.78,
    trial_dementia_adjusted_rr_84_ci_high=.91,
    trial_stroke_hr_0_84=.76,
    trial_stroke_hr_0_84_ci_low=.72,
    trial_stroke_hr_0_84_ci_high=.81,
    trial_stroke_hr_49_84=.80,
    trial_stroke_hr_49_84_ci_low=.74,
    trial_stroke_hr_49_84_ci_high=.87,
    trial_death_hr_0_84=.88,
    trial_death_hr_0_84_ci_low=.83,
    trial_death_hr_0_84_ci_high=.95,
)
MEASURES = (
    "dementia_prevalence_84",
    "death_risk_0_84",
    "death_risk_49_84",
    "ever_stroke_risk_0_84",
    "stroke_events_per_survivor_49_84",
)


def trajectory():
    months = np.arange(1,85)
    e = 1.-(1.-POSTTRIAL_W)*np.maximum(months-48,0)/36.
    assert np.all(e[:48]==1.) and e[-1]==POSTTRIAL_W
    return e


def posttrial_rows(inputs,steady,fit):
    entry = initial_trial(inputs,fit.f,steady.parameters)
    n = entry.sum()
    args = (inputs.trial_entry_ages,entry,steady.rates,steady.parameters.historical_parameters(),
            steady.A,fit.control_parameters)
    months = np.array([48,84])
    theta,*delta = fit.intervention_parameters
    hr = np.array([fit.targets.hr_lt60,fit.targets.hr_ge60])

    def run(hr,theta,delta,exponents):
        events = np.zeros(2)
        snapshot = follow_up(*args,hr,theta,np.asarray(delta),months,exponents,events)
        np.testing.assert_allclose(snapshot[:,3]+snapshot[:,5],n,rtol=3e-13)
        start,end = snapshot
        values=(end[2]/end[5],end[3]/n,(end[3]-start[3])/start[5],end[4]/n,
                (events[1]-events[0])/start[5])
        assert np.isfinite(values).all() and min(values)>=0 and events[1]>=events[0]
        return snapshot,events,values

    _,_,control = run(np.ones(2),1.,np.ones(2),None)
    before,events_before,continued = run(hr,theta,delta,None)
    after,events_after,observed = run(hr,theta,delta,trajectory())
    np.testing.assert_array_equal(before[0],after[0])
    np.testing.assert_array_equal(events_before[0],events_after[0])
    rows = []
    for name,arm in (("continued",continued),("observed",observed)):
        row = dict(f=fit.f,trajectory=name)
        for field,a,b in zip(MEASURES,control,arm,strict=True):
            row.update({f"control_{field}":a,f"intervention_{field}":b,f"{field}_rr":b/a})
        rows.append(row | TRIAL_BENCHMARKS)
    return rows
