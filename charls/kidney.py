"""Calculate eligibility cross-tabs and kidney disease sensitivities."""
from itertools import product

import numpy as np
import pandas as pd
import pyreadstat

from .cross_section import RAW, WAVE, three_or
from .eligibility import C2_GROUPS, SEX_LABEL, age_range, mean, ratio, sumw

MEASURES = ("eligible_over_htn","eligible_over_population","eligible_mean_sbp")
KEYS = ("scope","sex_group","age_group")




def strata(data):
    yield ("pooled","both","45+"),data
    for sex,(lo,hi,band) in product((1,2),C2_GROUPS):
        yield ("sex_age",SEX_LABEL[sex],band),data.loc[data.sex.eq(sex)&age_range(data.age,lo,hi)]


def crosstab(data,archive):
    out = []
    for key,g in strata(data):
        row = dict(zip(KEYS,key))|dict(n_common=len(g),weight_common=sumw(g))
        for h,e in product((1,0),(1,0)):
            part = g.loc[g.htn.eq(h)&g.eligible.eq(e)]
            row.update({f"htn{h}_eligible{e}_n":len(part),f"htn{h}_eligible{e}_weight":sumw(part)})
        actual = ratio(sumw(g.loc[g.eligible.eq(1)]),sumw(g.loc[g.htn.eq(1)]))
        expected = archive.loc[key,"eligible_over_htn"]
        row.update(eligible_over_htn=actual,c2_eligible_over_htn=expected,difference=actual-expected)
        out.append(row)
    return pd.DataFrame(out)


def join_field(data,path,field,*,wave=None):
    columns = ["ID","communityID",field]
    if wave is not None:
        columns.append(wave)
    source,meta = pyreadstat.read_dta(path,usecols=columns,user_missing=True)
    if wave is not None:
        source = source.loc[source[wave].eq(1)]
    assert source.ID.map(lambda x:isinstance(x,str) and len(x)==12 and x.isdecimal()).all()
    assert source.ID.is_unique
    linked = data[["ID","communityID"]].merge(source[["ID","communityID",field]],on="ID",
                    how="left",validate="one_to_one",suffixes=("_c2","_input"),indicator=True)
    matched = linked._merge.eq("both")
    same = linked.communityID_c2.eq(linked.communityID_input)
    assert not (matched&~same).any(),f"{field} community keys disagree"
    assert linked.ID.tolist()==data.ID.tolist()
    val = linked[field]
    val.index = data.index
    return val,meta.column_names_to_labels[field]


def with_kidney(data):
    harm=RAW/"Harmonized_CHARLS_D/H_CHARLS_D_Data.dta"
    diag,_ = join_field(data,harm,"r3kidneye",wave="inw3")
    self_report = pd.to_numeric(diag,errors="coerce").where(diag.isin([0,1]))
    creat_path=WAVE/"Blood.dta"
    modes = {"self_report":self_report}
    if creat_path.is_file():
        _,meta = pyreadstat.read_dta(creat_path,metadataonly=True)
        if "bl_crea" in meta.column_names:
            raw_creat,label = join_field(data,creat_path,"bl_crea")
            assert "mg/dl" in label.lower()
            cr = pd.to_numeric(raw_creat,errors="coerce").where(lambda s:np.isfinite(s)&s.gt(0))
            female=data.sex.eq(2)
            kappa = np.where(female,.7,.9)
            alpha = np.where(female,-.329,-.411)
            x=cr/kappa
            egfr=141.*np.minimum(x,1.)**alpha*np.maximum(x,1.)**-1.209*.993**data.age*np.where(female,1.018,1.)
            if egfr.notna().sum()>=.5*len(data):
                modes["egfr_or_self_report"]=three_or(egfr.lt(60).astype(float).where(egfr.notna()),self_report)
    return modes


def metrics(g,eligible):
    yes = g.loc[eligible.eq(1)]
    return (ratio(sumw(yes),sumw(g.loc[g.htn.eq(1)])),ratio(sumw(yes),sumw(g)),mean(yes,"sbp","w_bio"))


def ckd_table(data,archive,modes):
    rows = []
    low = data.sbp.ge(130)|data.dbp.ge(80)
    for mode,ckd in modes.items():
        # Prior eligibility stays positive. Kidney status is decisive only at the lower cutoff.
        eligible = ckd.mask(~low,0.).mask(data.eligible.eq(1),1.)
        assert not (data.eligible.eq(1)&eligible.ne(1)).any()
        for key,g in strata(data):
            kg,eg = ckd.loc[g.index],eligible.loc[g.index]
            matched = g.loc[eg.notna()]
            point = metrics(matched,eg.loc[matched.index])
            matched_ref = metrics(matched,matched.eligible)
            ref = archive.loc[key,list(MEASURES)].to_numpy(float)
            row = dict(zip(KEYS,key))|dict(ckd_definition=mode,n_c2=len(g),
                       ckd_n=int(kg.eq(1).sum()),ckd_missing_n=int(kg.isna().sum()),
                       n_augmented_eligibility_known=len(matched),n_augmented_eligibility_missing=int(eg.isna().sum()),
                       additional_eligible_n=int((eg.eq(1)&g.eligible.eq(0)).sum()),
                       known_weight=sumw(matched),psu_count=matched.communityID.nunique())
            for name,v,r,m in zip(MEASURES,point,ref,matched_ref,strict=True):
                row.update({name:v,f"c2_{name}":r,f"{name}_difference":v-r,
                            f"matched_c2_{name}":m,f"{name}_difference_matched":v-m})
            denominator = sumw(g.loc[g.htn.eq(1)])
            pos=sumw(g.loc[eg.eq(1)])
            row.update(full_c2_r_lower=ratio(pos,denominator),
                       full_c2_r_upper=ratio(pos+sumw(g.loc[eg.isna()]),denominator))
            rows.append(row)
    return pd.DataFrame(rows)
