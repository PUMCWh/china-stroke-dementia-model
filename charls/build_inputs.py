"""Regenerate the model's CHARLS aggregate inputs from the licensed releases."""
from argparse import ArgumentParser
from pathlib import Path
import os

REPOSITORY = Path(__file__).resolve().parents[1]


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--charls-dir",type=Path,required=True,help="root of the local CHARLS data releases")
    cli.add_argument("--output",type=Path,default=REPOSITORY/"results"/"charls_inputs")
    args = cli.parse_args()
    raw, output = args.charls_dir.resolve(), args.output.resolve()
    if not raw.is_dir():
        cli.error("The CHARLS data directory does not exist")
    if raw==output or raw in output.parents:
        cli.error("Choose an output directory outside the licensed data directory")
    output.mkdir(parents=True,exist_ok=True)
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CSDM_CHARLS_DIR"] = str(raw)
    os.environ["CSDM_CHARLS_OUTPUT"] = str(output)

    import numpy as np
    import pandas as pd
    from .cross_section import load_charls, write
    from .eligibility import c2
    from .kidney import KEYS, MEASURES, ckd_table, crosstab, with_kidney
    from .panel import get_rate_ratios
    from .stroke_history import stroke_metrics
    from .systolic_adjustment import AGE_CUTOFFS, SBP_SHIFT, classify

    cross = load_charls()
    sample = cross.loc[cross.crosssection.eq(1)]
    assert len(sample) == cross.w_ind.notna().sum()
    known_demo = sample.sex.notna() & sample.urban.notna() & sample.region.notna()
    history = sample.loc[sample.age.between(45,84) & known_demo & sample.w_ind.notna()].assign(w=lambda x:x.w_ind)
    write(stroke_metrics(history),"A7_stroke_history.csv")

    age = sample.loc[sample.age.ge(45)]
    paired = age.loc[age.sex.notna() & age.urban.notna() & age.sbp.notna() & age.dbp.notna()]
    weighted = paired.loc[paired.w_bio.notna() & paired.w_bio.gt(0)]
    bp = weighted.loc[weighted.antiht.notna()]
    base = classify(bp)
    controlled = bp.antiht.eq(1) & bp.sbp.lt(130) & bp.dbp.lt(80)
    assert (base.htn.eq(1) & base.eligible.ne(1)).equals(controlled)

    eligibility = c2(base)
    assert eligibility.sex_age_parameter.sum()==10
    assert eligibility.loc[eligibility.sex_age_parameter,["eligible_over_htn","bp_exponent"]].notna().all().all()
    write(eligibility,"C2_eligible_ratio.csv")

    groups = np.digitize(bp.age.to_numpy(float),AGE_CUTOFFS)
    changed = classify(bp.assign(sbp=bp.sbp+SBP_SHIFT[groups]))
    pd.testing.assert_series_equal(changed.dbp,base.dbp)
    assert changed.index.equals(base.index) and (changed.htn >= base.htn).all()
    assert not (base.eligible.eq(1) & changed.eligible.ne(1)).any()
    adjusted = c2(changed)
    assert adjusted.shape==eligibility.shape and adjusted.sex_age_parameter.sum()==10
    write(adjusted,"C7_eligible_ratio_adjusted.csv")

    archive = pd.read_csv(REPOSITORY/"inputs"/"C2_eligible_ratio.csv")
    for key in ("n_common","n_htn","n_eligible","n_psu",*MEASURES):
        np.testing.assert_allclose(eligibility[key],archive[key],rtol=1e-9,atol=0)
    known = base.loc[base.eligible.notna()]
    assert known.ID.is_unique
    cells = archive.set_index(list(KEYS))
    write(crosstab(known,cells),"C8_htn_eligibility_crosstab.csv")
    write(ckd_table(known,cells,with_kidney(known)),"C9_eligible_ckd.csv")

    ratios = get_rate_ratios()
    columns = ["parameter","weighting","primary_model_value"]
    write(ratios.loc[ratios.weighting.eq("unweighted"),columns],"C4_rate_ratios.csv")
    print(f"Six aggregate tables saved to {output}",flush=True)


if __name__=="__main__":
    main()
