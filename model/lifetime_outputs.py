"""Calculate cohort, delayed-start and sensitivity results."""
from dataclasses import replace

import pandas as pd

from cohort_lifetime import extended_lifetime
from model_inputs import CENTER_F, YEARS, write_csv
from natural_history import PhysicalMortalityError, project
from scenarios import (CORE_SCENARIOS, ParameterRun, StepFailed, all_projections, effects_for, endpoint,
                       run_parameter_set, pct, structural_settings)
from state_model import NO_EFFECT
from lifetime_tables import (DELAY_YEARS, PY_SENS_FIELDS, RESULT_FILES, SENS_LIFE_FIELDS,
                      delay_totals)
from trial_calibration import CENTER_TRIAL



def delayed_forecasts(inputs,steady,trials,reference):
    effects = effects_for(inputs,steady.parameters,"F1",trials)
    out = {}
    for y in DELAY_YEARS:
        delayed = effects.copy()
        delayed[:y-int(YEARS[1])] = NO_EFFECT
        out[y] = delay_totals(project(inputs,steady,delayed,reference))
    return out




def add_sensitivity_outputs(inputs,run,row,*,retain_kappa=False):
    s,fit,projections = run.steady,run.trial,run.projections
    life = pd.DataFrame(extended_lifetime(inputs,s,{CENTER_F:fit},("F0",*CORE_SCENARIOS),
                                          start_ages=(40,),retain_kappa=retain_kappa))
    both = life.loc[life.sex.eq("both_1_to_1")].set_index("scenario")
    assert both.index.is_unique
    for f in SENS_LIFE_FIELDS:
        base = both.loc["F0",f]
        row[f"f0_{f}"] = base
        for tag in CORE_SCENARIOS:
            row[f"{tag.lower()}_vs_f0_{f}_diff"] = both.loc[tag,f]-base
    n0 = projections["F0"].national
    for tag in CORE_SCENARIOS:
        current = projections[tag].national
        for f in PY_SENS_FIELDS:
            event = f.removeprefix("cumulative_")
            row[f"{tag.lower()}_vs_f0_{f}_diff"] = endpoint(current,event)-endpoint(n0,event)
    for name, field in (("incident_dementia", "incident_dementia"),
                        ("first_stroke", "first_stroke_total")):
        row[f"f1_vs_f0_{name}_pct"] = pct(endpoint(projections["F1"].national,field),endpoint(n0,field))
    row["status"] = "estimated"


def sensitivity(inputs,p,center):
    out = []
    for label,key,value,method,f,parameters in structural_settings(p):
        row = dict(setting=label,status="failed",failure_step="",failure_detail="")
        expected = replace(CENTER_TRIAL,stroke_control=value) if key=="stroke_control" else CENTER_TRIAL
        try:
            series = center if label=="reference" else run_parameter_set(inputs,parameters,method=method,
                                                                          f=f,targets=expected)
            add_sensitivity_outputs(inputs,series,row)
        except StepFailed as exc:
            row.update(failure_step=exc.step,failure_detail=str(exc))
        out.append(row)

    row = dict(setting="kappa_in_forecast",status="failed",failure_step="",failure_detail="")
    steady,fit = center.steady,center.trial
    try:
        projs = all_projections(inputs,steady,{CENTER_F:fit},project(inputs,steady,retain_kappa=True),
                                CORE_SCENARIOS,retain_kappa=True)
        add_sensitivity_outputs(inputs,ParameterRun(steady,fit,projs,None),row,retain_kappa=True)
    except (PhysicalMortalityError,StepFailed) as exc:
        row.update(failure_step=getattr(exc,"step","F0"),failure_detail=str(exc))
    out.append(row)
    frame = pd.DataFrame(out)
    write_csv(frame,RESULT_FILES["H3"])
    print(f"H3: {frame.status.eq('estimated').sum()}/{len(frame)} settings estimated",flush=True)
