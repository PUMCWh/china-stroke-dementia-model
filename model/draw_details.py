"""Calculate draw-specific trial and age-gradient outcomes."""

import numpy as np

from decomposition import (decomposition, decomposition_values, scenario_values)
from model_inputs import CENTER_F
from natural_history import project
from scenarios import ParameterRun, all_projections
from trial_followup import fit_age_gradient, trial_rows

TRACE_SCENARIOS = ("F0", "F1", "F1u", "F1g")


def supplement_one(inputs, draw, run, failure, *, on_projections=None, trace_eligibility=()):
    gradient_effects = None
    additional = {"F1n_fit_status": "unavailable", "F1n_failure_detail": "",
                  "F1n_max_absolute_residual": np.nan}
    if failure is not None:
        additional["F1n_failure_detail"] = failure.step
        if failure.step == "E_age_specific":
            # This fitting error leaves a valid steady state and aggregate trial fit.
            # Outcomes that do not need age-specific effects can still be estimated.
            steady, fit = failure.steady, failure.trial
            baseline = project(inputs, steady, trace_eligibility=True)
            projections = all_projections(inputs, steady, {CENTER_F: fit}, baseline,
                                          ("F1", "F1u", "F1a", "F1b"),
                                          trace_eligibility=TRACE_SCENARIOS)
            run = ParameterRun(steady, fit, projections, None)

    trial_record = {}
    projections = {}
    if run is not None:
        steady, fit = run.steady, run.trial
        trials = {CENTER_F: fit}
        trial_record = trial_rows(inputs, steady, fit, "T", (48,))[0]
        additional.update({f"trial_T48_{k}": v for k, v in trial_record.items()
                           if k not in {"f", "rate_set", "months"}})
        projections = dict(run.projections)
        baseline = projections["F0"]
        extras = all_projections(inputs, steady, trials, baseline, ("F1h", "FE"),
                                 trace_eligibility=trace_eligibility)
        projections.update(extras)
        additional.update(F1n_fit_status="failed", F1n_failure_detail="")
        try:
            gradient = fit_age_gradient(inputs, steady, fit)
            residual = np.max(np.abs(gradient.residuals))
            additional["F1n_max_absolute_residual"] = residual
            if gradient.estimated:
                gradient_effects = gradient.effects
                models = all_projections(inputs, steady, trials, baseline, ("F1n",),
                                         trace_eligibility=("F1n",), gradient_fit=gradient.effects)
                projections["F1n"] = models["F1n"]
                additional.update({f"F1n_fit_{k}": v for k, v in gradient.record().items()})
                additional["F1n_fit_status"] = "estimated"
            else:
                reason = f"maximum residual {residual:.9g} exceeds tolerance"
                bounds = gradient.active_bounds()
                if bounds:
                    reason += f" at bounds {', '.join(bounds)}"
                additional["F1n_failure_detail"] = reason
        except (ValueError, FloatingPointError) as exc:
            additional["F1n_failure_detail"] = str(exc)
    rows, forecasts = decomposition(projections, draw["trial_dementia_rr"], trial_record)
    additional.update(decomposition_values(rows))
    additional.update(scenario_values(forecasts))
    if on_projections is not None:
        on_projections(run, projections, gradient_effects)
    return additional
