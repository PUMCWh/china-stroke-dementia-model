"""Read aggregate model inputs and construct age and time curves."""
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.special import expit

import numpy as np
import pandas as pd

from age_curves import fit_age, prevalence_at, scale_chan
from literature import STROKE_PR

from paths import ANNUAL_OUTPUTS, BASE_YEAR, INPUTS, NATURAL_HISTORY, ROOT
from fatality import AGES_30DAY, FATALITY_POINT
SEXES = ("male", "female")
AGES = np.arange(40, 101)
CALIBRATION_YEAR = 2025
YEARS = np.arange(BASE_YEAR, 2051)
AGE_GROUPS = ("45–49", "50–59", "60–69", "70–79", "80+")
C2_ANCHORS = [47.5, 55, 65, 75, 85]
STROKE_AGES = [45, 55, 65, 75, 85]
STROKE_FIRST_RATES = np.array([138.7, 344.8, 666.1, 1338.1, 2749.4])/100_000
FIRST_STROKE_CASES = np.array([176, 686, 1251, 1384, 952])
STROKE_DEATH_CASES = np.array([32, 130, 392, 772, 1815])
S1_BETA = .06
NONFATAL_FLAT = .5237
MRR_E_TARGET = 1.422
STROKE_PREVALENCE = np.array([.005, .022, .048, .071, .060])
STROKE_SEX_MODIFIERS = np.array([1.126, .873])
STROKE_PREV_SEX = np.array([1.115, .885])
HTN_ANCHORS = [35, 45, 55, 65, 70, 80]
HTN_2018 = np.array([[.204, .318, .465, .553], [.084, .208, .409, .546]])
BASE_SBP_REFERENCE = 134.8
TRIAL_NET_SBP = 22.0
POSTTRIAL_W = 15.0 / 21.8
CENTER_F = .125
TRIAL_F = (0., CENTER_F, .25, .5)
TRIAL_START_F = (0., .25, .5)


def solve_s1():
    def indifference(alpha):
        values = expit(alpha - S1_BETA * (np.array(STROKE_AGES) - 65))
        return np.average(values, weights=FIRST_STROKE_CASES) - NONFATAL_FLAT
    alpha = brentq(indifference, -20., 20., xtol=1e-14)
    return alpha, expit(alpha - S1_BETA * (np.array(STROKE_AGES) - 65))


S1_ALPHA, S1_MIDPOINTS = solve_s1()


def survival_anchors(u):
    fatal80 = 793. + 159. * u
    phi = (2119. - fatal80)/1326.
    return 1. - np.r_[phi*STROKE_DEATH_CASES[:4],fatal80]/FIRST_STROKE_CASES


def stroke_incidence_age(multipliers, age=AGES):
    values = np.log(STROKE_FIRST_RATES * np.asarray(multipliers))
    log_rate = np.interp(age,STROKE_AGES,values)
    low_slope = (values[1]-values[0])/(STROKE_AGES[1]-STROKE_AGES[0])
    return np.exp(log_rate + low_slope*np.minimum(np.asarray(age)-STROKE_AGES[0],0.))


def wpp_survival_hazard(population):
    """Calculate cohort survival rates in WPP's July-to-July age grid."""
    ratio = np.empty_like(population[:-1])
    ratio[:, :, :-2] = population[1:, :, 1:-1] / population[:-1, :, :-2]
    open_ratio = population[1:, :, -1] / population[:-1, :, -2:].sum(axis=2)
    ratio[:, :, -2:] = open_ratio[:, :, None]
    assert np.isfinite(ratio).all() and (ratio > 0).all()
    return ratio, np.where(ratio > 1., 1e-6, -np.log(ratio))


@dataclass(frozen=True)
class Parameters:
    rr_es: float = 3.0
    mrr_e: float = 1.3
    mrr_s: float = 2.0
    mrr_d: float = 1.94
    rr_ed: float = 1.2
    rr_c: float = 1.69
    rho: float = .029
    u: float = .5
    pr_target: float = STROKE_PR
    sbp_reference: float = BASE_SBP_REFERENCE
    eligibility_curve: str = "monitoring"
    nonfatal_mode: str = "allocation"
    align_stroke: bool = True
    stroke_curve: str = "tu"
    mrr_s_old: float | None = None
    stroke_rate_multipliers: tuple = (1., 1., 1., 1., 1.)
    prevalence_odds_multiplier: float = 1.
    eligibility_multiplier: float = 1.
    fatality_30day: tuple | None = None
    recurrent_fatality: bool = False

    def s_at(self, age):
        age = np.asarray(age, dtype=float)
        if self.fatality_30day is not None:
            return np.interp(age, AGES_30DAY, 1.-np.asarray(self.fatality_30day))
        if self.nonfatal_mode == "S1":
            return expit(S1_ALPHA - S1_BETA * (age - 65))
        if self.nonfatal_mode == "constant":
            return np.full(age.shape, NONFATAL_FLAT)
        return np.interp(age, STROKE_AGES, survival_anchors(self.u))

    @property
    def allow_flat_zero_background(self):
        return self.nonfatal_mode == "constant"

    def rates_by_age(self, age, s_age):
        age = np.asarray(age)
        out = np.broadcast_to([self.rr_es, self.mrr_e, self.mrr_s, self.mrr_d, self.rr_ed,
                               self.rr_c, self.rho, 0.], (len(age),8)).copy()
        if self.mrr_s_old is not None:
            out[age >= 70, 2] = self.mrr_s_old
        out[:,7] = self.s_at(s_age)
        if self.recurrent_fatality:
            recurrent_cfr = np.interp(s_age, AGES_30DAY, FATALITY_POINT)
            out = np.column_stack((out,recurrent_cfr))
        return out

    def historical_parameters(self):
        return self.rates_by_age(AGES, AGES+.5)

    def projection_parameters(self):
        return self.rates_by_age(np.minimum(AGES+1, 100), np.minimum(AGES+1, 100.5))


@dataclass
class Inputs:
    historical_mortality: np.ndarray  # Sex by age
    future_population: np.ndarray     # Year by sex by age
    future_deaths: np.ndarray         # Year by sex by age
    prevalence: np.ndarray
    eligibility_main: np.ndarray
    eligibility_charls: np.ndarray
    htn_curve: np.ndarray
    eligible_over_htn: np.ndarray
    eligible_mean_sbp: np.ndarray
    rural_eligible_fraction: float
    trial_entry_ages: np.ndarray
    trial_entry_mass: np.ndarray
    trial_entry_prevalence: np.ndarray
    trial_starts: np.ndarray
    lipid_usage: np.ndarray
    lipid_hazards: np.ndarray
    survival_ratio: np.ndarray
    survival_hazard: np.ndarray
    stroke_target_tu: np.ndarray
    stroke_target_charls: np.ndarray
    adjusted_r: np.ndarray
    adjusted_sbp: np.ndarray
    calibration_population: np.ndarray
    eligibility_support: np.ndarray | None = None

    def eligibility(self, parameters):
        mode = parameters.eligibility_curve
        curves = dict(monitoring=self.eligibility_main, charls=self.eligibility_charls,
                      support=self.eligibility_support, corrected_sbp=self.htn_curve*self.adjusted_r)
        if curves.get(mode) is None:
            raise ValueError(f"Eligibility input is unavailable for {mode}")
        return np.minimum(curves[mode] * parameters.eligibility_multiplier, .95)

    def dementia_target(self, parameters, *, trial=False):
        p = self.trial_entry_prevalence if trial else self.prevalence
        k = parameters.prevalence_odds_multiplier
        return p * k / (1. + p * (k - 1.))

    def x_for(self, parameters):
        sbp = self.adjusted_sbp if parameters.eligibility_curve=="corrected_sbp" else self.eligible_mean_sbp
        return np.clip((sbp-parameters.sbp_reference)/TRIAL_NET_SBP, 0, 1.5)

    def stroke_target(self,parameters):
        return self.stroke_target_charls if parameters.stroke_curve=="charls" else self.stroke_target_tu


def write_csv(data, filename):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    if filename in ANNUAL_OUTPUTS:
        data = data.assign(period_start=(data.year.astype(int)-1).astype(str)+"-07-01")
    file = ROOT / filename
    pending = file.with_suffix(".csv.tmp")
    data.to_csv(pending, index=False, encoding="utf-8-sig", float_format="%.12g")
    pending.replace(file)




def raw_wpp():
    cells = pd.read_csv(INPUTS / "WPP2024_China_cells.csv")
    assert not cells.duplicated(["quantity", "sex", "year", "age"]).any()
    pop2020 = cells.loc[(cells.year.eq(2020)) & cells.sex.eq("both_sexes") & cells.quantity.eq("population")]
    assert np.array_equal(pop2020.sort_values("age").age, np.arange(101))
    ipop = pop2020.sort_values("age").value_thousands.to_numpy()
    hist = (cells.loc[cells.year.between(2018, 2023)]
            .groupby(["sex", "age", "quantity"])["value_thousands"].sum().unstack("quantity"))
    historical_mortality = np.stack([(hist.loc[s].loc[AGES, "deaths"] / hist.loc[s].loc[AGES, "population"])
                                     .to_numpy(dtype=float) for s in SEXES])
    future = cells.loc[cells.year.isin(YEARS)].set_index(["quantity", "year", "sex", "age"])["value_thousands"]
    order = pd.MultiIndex.from_product([YEARS, SEXES, AGES], names=["year", "sex", "age"])
    counts = [(future.loc[kind].reindex(order).to_numpy().reshape(len(YEARS), 2, len(AGES))*1000)
              for kind in ("population", "deaths")]
    assert np.isfinite(historical_mortality).all() and (historical_mortality > 0).all()
    assert all(np.isfinite(x).all() and (x > 0).all() for x in counts)
    calibration_population = counts[0][0] if BASE_YEAR==CALIBRATION_YEAR else (
        cells.query("year == @CALIBRATION_YEAR and quantity == 'population'")
        .set_index(["sex","age"]).value_thousands
        .reindex(pd.MultiIndex.from_product([SEXES,AGES])).to_numpy().reshape(2,len(AGES))*1000.
    )
    assert np.isfinite(calibration_population).all() and (calibration_population>0.).all()
    return ipop, historical_mortality, *counts, calibration_population


def from_support():
    table = pd.read_csv(INPUTS / "A4_eligible_support.csv",
                        usecols=["sex_group", "age_group", "eligible_weighted_n", "cell_weighted_n"])
    bounds = table.age_group.str.extract(r"^(\d+)\D+(\d+)$").astype(int)
    table["mid_age"] = (bounds[0]+bounds[1]+1)/2
    tab = table.groupby(["sex_group", "mid_age"])[["eligible_weighted_n", "cell_weighted_n"]].sum()
    curve = []
    for sex in SEXES:
        g = tab.loc[sex].sort_index()
        assert len(g) == 10 and (g.cell_weighted_n > 0).all()
        curve.append(np.interp(AGES, g.index, g.eligible_weighted_n/g.cell_weighted_n))
    return np.minimum(np.array(curve), .95)


def from_charls_stroke():
    tab = pd.read_csv(INPUTS/"A7_stroke_history.csv").query("scope == 'settlement_sex_age10'").copy()
    assert len(tab)==20 and tab.analysis_weight.gt(0).all()
    tab["weighted_stroke"] = tab.analysis_weight*tab.stroke_fraction
    total = tab.groupby(["sex_group","age10_lower"])[["weighted_stroke","analysis_weight"]].sum()
    ratio = total.weighted_stroke/total.analysis_weight
    return np.vstack([np.interp(AGES,[40,47.5,55,65,75,82.5],np.r_[.003,ratio.loc[sex].sort_index()])
                      for sex in SEXES])


def interpolate_c2(file):
    c2 = file if isinstance(file,pd.DataFrame) else pd.read_csv(file)
    sub = c2.loc[c2.scope.eq("sex_age")].set_index(["sex_group", "age_group"])
    ix = pd.MultiIndex.from_product([SEXES, AGE_GROUPS], names=sub.index.names)
    assert sub.index.is_unique and len(sub) == 10
    matrix = sub.reindex(ix)

    def by_band(name):
        vals = matrix[name].to_numpy().reshape(2, 5)
        assert np.isfinite(vals).all()
        return vals

    def interpolate(field):
        return np.vstack([np.interp(AGES, C2_ANCHORS, y) for y in by_band(field)])

    return tuple(interpolate(field) for field in
                 ("eligible_over_htn","eligible_mean_sbp","eligible_over_population"))


def read_inputs(*, include_support=False, adjusted_c2=None):
    ipop, historical, pop, deaths, calibration_population = raw_wpp()
    offsets, _ = scale_chan(ipop)
    ages, mass, _ = fit_age()
    P = prevalence_at(AGES.astype(float), offsets)
    r,c2_sbp,charls = interpolate_c2(INPUTS/"C2_eligible_ratio.csv")
    if adjusted_c2 is None:
        adjusted_c2 = INPUTS/"C7_eligible_ratio_adjusted.csv"
    adjusted_r,adjusted_sbp,_ = interpolate_c2(adjusted_c2)
    ht_anchors = np.concatenate([HTN_2018, HTN_2018[:, -1, None]*[1.111, 1.200]], axis=1)
    H = np.vstack([np.interp(AGES, HTN_ANCHORS, h) for h in ht_anchors])
    e = np.minimum(H*r, .95)
    charls_e = np.minimum(charls, .95)
    rural = .4652
    c4 = pd.read_csv(INPUTS / "C4_rate_ratios.csv").query("weighting == 'unweighted'").set_index("parameter")
    params = Parameters(rr_es=float(c4.loc["RR_ES", "primary_model_value"]),
                        mrr_e=MRR_E_TARGET,
                        mrr_s=float(c4.loc["MRR_S", "primary_model_value"]),
                        fatality_30day=FATALITY_POINT if NATURAL_HISTORY=="fatality_30day" else None)
    trial_initial_values = pd.read_csv(INPUTS / "B1_calibration.csv")
    starts = (trial_initial_values.loc[trial_initial_values.design.eq("K1") & trial_initial_values.mrr.eq(1.94)].set_index("f")
              .loc[list(TRIAL_START_F), ["c","k","theta"]].to_numpy(float))

    ratio, hazard = wpp_survival_hazard(pop)
    tu_shape = np.interp(AGES,[40,*STROKE_AGES],np.r_[.003,STROKE_PREVALENCE])
    out = Inputs(historical, pop, deaths, P, e, charls_e, H, r, c2_sbp, rural,
                 ages, mass, prevalence_at(ages.astype(float), offsets), starts,
                 np.array([.220, .0699]), np.array([.871, .890]), ratio, hazard,
                 STROKE_PREV_SEX[:,None]*tu_shape, from_charls_stroke(), adjusted_r, adjusted_sbp, calibration_population)
    if include_support:
        out.eligibility_support = from_support()
    return out, params
