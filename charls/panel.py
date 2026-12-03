"""Construct CHARLS follow-up and estimate model rate ratios."""

import numpy as np
import pandas as pd
import pyreadstat
from scipy.optimize import root
from scipy.stats import norm

from .cross_section import RAW, three_or

PATH = RAW / "Harmonized_CHARLS_D" / "H_CHARLS_D_Data.dta"
WAVES = (1, 2, 3, 4)
DATES = [f"r{w}{v}" for w in WAVES for v in ("iwy", "iwm")]
STATUS = [f"r{w}iwstat" for w in WAVES]
STROKE = [f"r{w}stroke" for w in WAVES]
STROKE_FLAGS = [f"r{w}strokf" for w in WAVES]
BASELINE = ["inw1", "r1agey", "r1systo", "r1diasto", "ragender", "r1rxhibp_c",
            "r1hearte", "r1diabe", "r1wtrespbiob", "radyear", "radmonth"]
FALLBACK = {"RR_ES": 3.0, "MRR_E": 1.3, "MRR_S": 2.0}
CONTACT_FILES = {3: RAW / "2015charls" / "Sample_Infor.dta",
                 4: RAW / "2018charls" / "Sample_Infor.dta"}


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def binary(series):
    return numeric(series).where(lambda x: x.isin([0, 1]))


def month(year, month_number):
    y, m = numeric(year), numeric(month_number)
    return (12*y + m - 1).where(y.between(2011, 2019) & m.between(1, 12))


def full_eligibility(sbp, dbp, drugs, heart, stroke, diabetes):
    """High BP qualifies at any history; lower BP requires medication or comorbidity."""
    known_pressure = sbp.notna() & dbp.notna()
    hi = sbp.ge(140) | dbp.ge(90)
    low = sbp.ge(130) | dbp.ge(80)
    risk = three_or(drugs, heart, stroke, diabetes)
    yes = known_pressure & (hi | (low & risk.eq(1)))
    no = known_pressure & ~hi & (~low | risk.eq(0))
    return pd.Series(np.select([yes, no], [1., 0.], default=np.nan), index=sbp.index)


def load_panel():
    ids = ["ID", "ID_w1", "communityID"]
    fields = ids + BASELINE + DATES + STATUS + STROKE + STROKE_FLAGS
    data, meta = pyreadstat.read_dta(PATH, usecols=fields, user_missing=True)
    assert data.ID.map(lambda x: isinstance(x, str) and len(x) == 12 and x.isdigit()).all()
    assert data.ID.is_unique and set(fields) == set(data)
    wave1 = data.inw1.eq(1)
    assert data.loc[wave1, "ID_w1"].is_unique and (data.loc[wave1, "communityID"].str.len() == 7).all()
    assert data.loc[wave1, "ID_w1"].map(lambda x: isinstance(x, str) and len(x) == 11 and x.isdigit()).all()
    contacts = {}
    for wave, path in CONTACT_FILES.items():
        raw, _ = pyreadstat.read_dta(path, usecols=["ID", "communityID", "died", "iyear", "imonth", "versionID"],
                                    user_missing=True)
        assert raw.ID.is_unique and raw.ID.map(lambda x: isinstance(x, str) and len(x) == 12).all()
        raw["sample_contact"] = month(raw.iyear, raw.imonth)
        raw = raw.rename(columns={"communityID": "raw_community"})
        compare = data[["ID", "communityID", f"r{wave}iwstat", f"r{wave}iwy", f"r{wave}iwm"]].merge(
            raw, how="left", on="ID", validate="one_to_one", indicator=True
        )
        same_vital = ((compare[f"r{wave}iwstat"].isin([1, 4]) & compare.died.eq(0)) |
                      (compare[f"r{wave}iwstat"].isin([5, 6]) & compare.died.eq(1)))
        contacts[wave] = pd.Series(compare.sample_contact.where(same_vital).to_numpy(), index=data.index)

    return data, contacts


def followup(data, contacts):
    """Find the first death ascertainment and first stroke report after cohort entry."""
    n = len(data)
    visit = [month(data[f"r{w}iwy"], data[f"r{w}iwm"]) for w in WAVES]
    vital = [numeric(data[f"r{w}iwstat"]) for w in WAVES]
    baseline = visit[0].to_numpy(float)
    cohort = data.inw1.eq(1) & vital[0].eq(1) & numeric(data.r1agey).ge(45)
    sbp, dbp = numeric(data.r1systo), numeric(data.r1diasto)
    measured = sbp.gt(dbp) & dbp.gt(0)
    age = numeric(data.r1agey)
    sex = numeric(data.ragender).where(lambda x: x.isin([1, 2]))
    stroke = binary(data.r1stroke)
    eligible = full_eligibility(sbp.where(measured), dbp.where(measured), binary(data.r1rxhibp_c),
                                binary(data.r1hearte), stroke, binary(data.r1diabe))
    base = cohort & measured & visit[0].notna() & eligible.notna() & sex.notna()

    detected = np.zeros(n, dtype=bool)
    death_month = np.full(n, np.nan)
    death_method = np.full(n, "", dtype=object)
    stated_death = month(data.radyear, data.radmonth).to_numpy(float)
    last_alive = baseline.copy()
    last_stroke_free = np.where(stroke.eq(0), baseline, np.nan)
    stroke_month = np.full(n, np.nan)
    missing_contact = pd.Series(np.nan, index=data.index)

    for w in (2, 3, 4):
        contact = contacts.get(w, missing_contact).to_numpy(float)
        diagnosed = vital[w-1].isin([5, 6]).to_numpy()
        new_death = diagnosed & ~detected & base.to_numpy()
        wave_center = float(visit[w-1].loc[vital[w-1].eq(1)].median())
        death_upper = np.where(np.isfinite(contact), contact, wave_center)
        midpoint = (last_alive+death_upper)/2
        date_known = new_death & np.isfinite(stated_death)
        unusable = date_known & (stated_death <= last_alive)
        midpoint_ok = new_death & ~np.isfinite(stated_death) & (death_upper > last_alive)
        date_ok = date_known & ~unusable
        death_month[date_ok] = stated_death[date_ok]
        death_month[midpoint_ok] = midpoint[midpoint_ok]
        death_method[date_ok] = "reported_month"
        death_method[midpoint_ok & np.isfinite(contact)] = "midpoint_record_contact"
        death_method[midpoint_ok & ~np.isfinite(contact)] = "midpoint_wave_median"
        death_method[unusable] = "reported_month_not_after_last_alive"
        death_method[new_death & ~date_ok & ~midpoint_ok & ~unusable] = "no_valid_midpoint"
        detected |= new_death

        observed_alive = vital[w-1].isin([1, 4]).to_numpy() & base.to_numpy() & ~detected
        h_contact = visit[w-1].to_numpy(float)
        alive_time = np.where(np.isfinite(h_contact), h_contact,
                              np.where(np.isfinite(contact), contact, wave_center))
        ordered_alive = observed_alive & (alive_time > last_alive)
        last_alive[ordered_alive] = alive_time[ordered_alive]
        valid_stroke_interview = vital[w-1].eq(1).to_numpy() & observed_alive & np.isfinite(h_contact)
        report = binary(data[f"r{w}stroke"]).to_numpy(float)
        risk = valid_stroke_interview & np.isfinite(last_stroke_free) & (h_contact > last_stroke_free)
        first_stroke = risk & (report == 1) & ~np.isfinite(stroke_month)
        stroke_month[first_stroke] = (last_stroke_free[first_stroke]+h_contact[first_stroke])/2
        updated_free = risk & (report == 0) & ~np.isfinite(stroke_month)
        last_stroke_free[updated_free] = h_contact[updated_free]
    dated_methods = ["reported_month", "midpoint_record_contact", "midpoint_wave_median"]
    assert np.array_equal(np.isfinite(death_month), detected & np.isin(death_method, dated_methods))
    mort_time = (np.where(detected, death_month, last_alive)-baseline)/12
    assert (mort_time[np.isfinite(death_month)] > 0).all()
    stroke_time = (np.where(np.isfinite(stroke_month), stroke_month, last_stroke_free)-baseline)/12
    if np.any(np.isfinite(death_month) & np.isfinite(stroke_month) & (stroke_month >= death_month)):
        raise ValueError("Stroke report interval conflicts with a dated death")
    calc = pd.DataFrame(
        dict(age=age, female=sex.eq(2).astype(float), eligible=eligible, prior_stroke=stroke,
             survey_weight=numeric(data.r1wtrespbiob), community=data.communityID,
             death=detected.astype(float), death_time=mort_time,
             stroke_event=np.isfinite(stroke_month).astype(float), stroke_time=stroke_time),
        index=data.index
    )
    mort_all = base & stroke.notna() & calc.death_time.gt(0)
    stroke_all = base & stroke.eq(0) & calc.stroke_time.gt(0)
    return calc.loc[stroke_all].copy(), calc.loc[mort_all].copy()


def poisson(cell, outcome, time, covariates, weights):
    """Profile age-group intercepts and form PSU-clustered sandwich CIs."""
    if cell.empty or cell[outcome].sum() <= 0:
        raise ValueError("no events")
    y = cell[outcome].to_numpy(float)
    t = cell[time].to_numpy(float)
    x = cell[covariates].to_numpy(float)
    g = np.unique((cell.age.to_numpy()//5).astype(int), return_inverse=True)[1]
    psu = np.unique(cell.community.to_numpy(), return_inverse=True)[1]
    age_events = np.bincount(g, weights=weights*y)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("covariate rank insufficient")
    wy = y*weights

    def stats(beta):
        intensity = t*weights*np.exp(np.clip(x@beta, -100, 100))
        age_sum = np.bincount(g, weights=intensity)
        mu = intensity*(age_events/age_sum)[g]
        means = np.column_stack([np.bincount(g, weights=intensity*x[:, j])/age_sum for j in range(x.shape[1])])
        centered = x-means[g]
        residual = wy-mu
        info = centered.T@(mu[:, None]*centered)
        return x.T@residual, info, centered*residual[:, None]

    fit = root(lambda z: stats(z)[0], np.zeros(x.shape[1]), jac=lambda z: -stats(z)[1], tol=1e-10)
    score, info, individual_scores = stats(fit.x)
    clusters = psu.max()+1
    if (np.max(np.abs(score)) > 1e-7 or np.linalg.matrix_rank(info) != x.shape[1] or
            clusters <= 1 or np.max(np.abs(fit.x)) > 20):
        raise ValueError(f"Poisson solution not supported: {fit.message}")
    by_psu = np.zeros((clusters, x.shape[1]))
    np.add.at(by_psu, psu, individual_scores)
    bread = np.linalg.inv(info)
    vcov = bread @ (by_psu.T@by_psu * clusters/(clusters-1)) @ bread
    se = np.sqrt(np.diag(vcov))
    if not np.isfinite(se).all() or (se <= 0).any():
        raise ValueError("undefined cluster robust standard error")
    bounds = np.exp(fit.x[None, :] + norm.ppf([.025, .975])[:, None]*se[None, :])
    return np.exp(fit.x), bounds, clusters, int((age_events == 0).sum())


def get_rate_ratios():
    data, dates = load_panel()
    stroke, death = followup(data, dates)
    rows = []
    model_cases = [
        (stroke, "stroke_event", "stroke_time", ["eligible", "female"], {"RR_ES": "eligible"}),
        (death, "death", "death_time", ["eligible", "prior_stroke", "female"],
         {"MRR_E": "eligible", "MRR_S": "prior_stroke"}),
    ]
    for base, outcome, elapsed, covariates, targets in model_cases:
        for weighted in (False, True):
            cell = base.loc[base.survey_weight.gt(0) & np.isfinite(base.survey_weight)] if weighted else base
            raw_weights = cell.survey_weight.to_numpy(float) if weighted else np.ones(len(cell))
            weights = raw_weights / raw_weights.mean() if len(raw_weights) else raw_weights
            failure = ""
            try:
                ratios, ci, cl, zero_age = poisson(cell, outcome, elapsed, covariates, weights)
            except (ValueError, np.linalg.LinAlgError) as exc:
                failure = str(exc)
                cl, zero_age = cell.community.nunique(), None
            for name, exposure in targets.items():
                pos = cell[exposure].eq(1)
                py = cell[elapsed]
                cases = cell[outcome]
                j = covariates.index(exposure)
                rr, lo, hi = (np.nan, np.nan, np.nan) if failure else (ratios[j], ci[0, j], ci[1, j])
                rows.append(dict(
                    parameter=name, weighting="biomarker_w1" if weighted else "unweighted", exposure=exposure,
                    n=len(cell), n_psu=cl, exposure_0_n=int((~pos).sum()), exposure_1_n=int(pos.sum()),
                    events=int(cases.sum()), event_0=int(cases.loc[~pos].sum()), event_1=int(cases.loc[pos].sum()),
                    person_years=py.sum(), person_year_0=py.loc[~pos].sum(), person_year_1=py.loc[pos].sum(),
                    weighted_events=(raw_weights*cases).sum(), weighted_person_years=(raw_weights*py).sum(),
                    point=rr, ci_low=lo, ci_high=hi,
                    ci_excludes_1=bool(lo > 1 or hi < 1) if not failure else None,
                    no_event_age_groups=zero_age, fallback_used_for_primary=bool(failure and not weighted),
                    primary_model_value=(FALLBACK[name] if failure else rr) if not weighted else np.nan,
                    status=failure or "estimated",
                ))
    return pd.DataFrame(rows)
