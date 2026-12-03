"""Aggregate stroke history in the 2015 CHARLS survey."""


import numpy as np
import pandas as pd




def stroke_metrics(data):
    """Use the observed rural and urban sex-age cells in source order."""
    data = data.assign(age10=(data.age // 10 * 10).astype("Int16"))
    rows = []
    for (_,sex,age),cell in data.groupby(["urban","sex","age10"],sort=True,observed=True):
        known = cell.stroke.notna() & cell.heart.notna()
        stroke = cell.stroke.eq(1)
        weight = cell.loc[known,"w"].sum()
        rows.append(dict(scope="settlement_sex_age10",sex_group={1:"male",2:"female"}[sex],
                         age10_lower=int(age),analysis_weight=weight,
                         stroke_fraction=cell.loc[stroke & known,"w"].sum()/weight if weight>0 else np.nan))
    return pd.DataFrame(rows)
