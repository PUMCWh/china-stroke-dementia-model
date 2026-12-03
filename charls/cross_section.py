"""Read and harmonize the 2015 CHARLS cross-sectional exam and survey data."""

from lunardate import LunarDate
import numpy as np
import pandas as pd
import pyreadstat

from .paths import RAW, ROOT

WAVE = RAW / "2015charls"
PSU_PATH = RAW / "2013charls" / "PSU.dta"
KEYS = ["ID", "householdID", "communityID", "versionID"]
DISEASES = {"known_hypertension": 1, "diabetes": 3, "heart": 7, "stroke": 8}
HC_PREFIXES = ["da007_", "zda007_", "da007_w2_1_", "da007_w2_2_"]
HT_RX = ["da011s1", "da011s2", "da011s3"]
BP_FIELDS = ["qa003", "qa004", "qa007", "qa008", "qa011", "qa012"]
DEMO = ["ba000_w2_3", "ba004_w3", "ba004_w3_1", "ba004_w3_2", "ba002", "ba002_1", "ba002_2", "ba002_3", "ba003"]
# Raw province labels are matched using their source Unicode code points.
REGION_PROVINCES = {
    "Central": ["\u6cb3\u5357\u7701", "\u6e56\u5317\u7701", "\u6e56\u5357\u7701"],
    "East": ["\u4e0a\u6d77\u5e02", "\u6c5f\u82cf\u7701", "\u6d59\u6c5f\u7701", "\u5b89\u5fbd\u7701", "\u798f\u5efa\u7701", "\u6c5f\u897f\u7701", "\u5c71\u4e1c\u7701"],
    "North": ["\u5317\u4eac", "\u5929\u6d25", "\u6cb3\u5317\u7701", "\u5c71\u897f\u7701", "\u5185\u8499\u53e4\u81ea\u6cbb\u533a"],
    "Northeast": ["\u8fbd\u5b81\u7701", "\u5409\u6797\u7701", "\u9ed1\u9f99\u6c5f\u7701"],
    "Northwest": ["\u9655\u897f\u7701", "\u7518\u8083\u7701", "\u9752\u6d77\u7701", "\u5b81\u590f\u56de\u65cf\u81ea\u6cbb\u533a", "\u65b0\u7586\u7ef4\u543e\u5c14\u81ea\u6cbb\u533a"],
    "South": ["\u5e7f\u4e1c\u7701", "\u5e7f\u897f\u7701", "\u6d77\u5357\u7701"],
    "Southwest": ["\u91cd\u5e86\u5e02", "\u56db\u5ddd\u7701", "\u8d35\u5dde\u7701", "\u4e91\u5357\u7701", "\u897f\u85cf\u81ea\u6cbb\u533a"],
}


def write(frame, name):
    (frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)).to_csv(
        ROOT / name, index=False, encoding="utf-8-sig", float_format="%.12g"
    )


def value_code(series, mapping):
    return pd.to_numeric(series, errors="coerce").map(mapping)


def three_or(*series):
    table = pd.concat(series, axis=1)
    yes = table.eq(1).any(axis=1)
    no = table.eq(0).all(axis=1)
    return pd.Series(np.select([yes, no], [1.0, 0.0], default=np.nan), index=table.index)


def positive_weight(values):
    return np.isfinite(values) & (values > 0)




class SourceReader:

    def read(self, path, columns, primary_key="ID"):
        data, _ = pyreadstat.read_dta(path, usecols=columns, user_missing=True)
        assert set(data) == set(columns), (path.name, set(columns) - set(data))
        assert data[primary_key].map(lambda x: isinstance(x, str) and bool(x)).all(), (path.name, primary_key)
        assert not data[primary_key].duplicated().any(), (path.name, primary_key)
        return data

    def merge(self, base, module, name):
        joined = base.merge(module.drop(columns=KEYS[1:]), on="ID", how="left", validate="one_to_one", indicator="_link")
        joined["has_" + name] = joined.pop("_link").eq("both")
        return joined




def build_age(data):
    source = pd.Series(pd.NA, dtype="string", index=data.index)
    birth_year = pd.Series(np.nan, index=data.index)
    birth_month = pd.Series(np.nan, index=data.index)
    card = data.ba002.eq(1).fillna(False) & data.ba004_w3.eq(1).fillna(False)
    solar = data.ba002.eq(2).fillna(False) & data.ba003.eq(1).fillna(False)
    lunar = data.ba002.eq(2).fillna(False) & data.ba003.eq(2).fillna(False)
    for label, mask, year_field, month_field in [
        ("card_confirmed", card, "ba004_w3_1", "ba004_w3_2"),
        ("actual_solar", solar, "ba002_1", "ba002_2"),
    ]:
        year = pd.to_numeric(data[year_field], errors="coerce")
        month = pd.to_numeric(data[month_field], errors="coerce")
        valid = mask & year.between(1900, 2015)
        birth_year.loc[valid] = year[valid]
        birth_month.loc[valid] = month[valid].where(month[valid].between(1, 12))
        source.loc[valid] = label

    lunar_dates = data.loc[lunar, ["ba002_1", "ba002_2", "ba002_3"]].apply(pd.to_numeric, errors="coerce")
    for idx, (year, month, day) in zip(lunar_dates.index, lunar_dates.itertuples(index=False, name=None)):
        if not (1900 <= year <= 2015 and 1 <= month <= 12 and 1 <= day <= 30):
            continue
        try:
            date = LunarDate(int(year), int(month), int(day)).toSolarDate()
        except ValueError:
            continue
        birth_year.loc[idx], birth_month.loc[idx] = date.year, date.month
        source.loc[idx] = "actual_lunar_converted"

    year = pd.to_numeric(data.iyear, errors="coerce")
    month = pd.to_numeric(data.imonth, errors="coerce").where(lambda x: x.between(1, 12))
    # Harmonized CHARLS D uses June when the birth year is known and its month is missing.
    age = np.floor(((year-birth_year)*12 + month - birth_month.fillna(6)) / 12)
    age = age.where(age >= 0)
    return age


def diagnosis(data, i):
    direct = value_code(data[f"da007_{i}_"], {1: 1, 2: 0})
    follow_up = value_code(data[f"da007_w2_2_{i}_"], {1: 1, 2: 0})
    verify = value_code(data[f"da007_w2_1_{i}_"], {1: 1, 2: 2})
    prior_doctor = data[f"zda007_{i}_"].eq(1).fillna(False)
    prior = prior_doctor | data.zda008_1_.eq(1).fillna(False) if i == 1 else prior_doctor
    prior_case_agreed = prior & verify.eq(1)
    prior_noncase_rejected = ~prior & verify.eq(2)
    affirmed = prior_case_agreed | prior_noncase_rejected
    conflict = ((direct.notna() & follow_up.notna() & direct.ne(follow_up))
                | (affirmed & (direct.eq(0) | follow_up.eq(0))))
    reported = direct.combine_first(follow_up)
    verified_only = reported.isna() & affirmed
    reported.loc[verified_only] = 1
    reported.loc[conflict] = np.nan
    return reported


def medication(data, diagnosis_status, cols):
    chinese = data[cols[0]].eq(1).fillna(False)
    western = data[cols[1]].eq(2).fillna(False)
    none = data[cols[-1]].eq(len(cols)).fillna(False)
    reports_med = chinese | western
    conflicting = reports_med & none
    # Only a documented negative condition and blank medication slots imply the skip.
    structural = diagnosis_status.eq(0) & data[cols].isna().all(axis=1)
    answer = pd.Series(np.select([conflicting, reports_med, none | structural],
                                  [np.nan, 1., 0.], default=np.nan), index=data.index)
    return answer


def blood_pressure(data):
    systolic = data[BP_FIELDS[::2]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    diastolic = data[BP_FIELDS[1::2]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid_sbp = np.isfinite(systolic) & (systolic > 0) & ~np.isin(systolic, [993, 999])
    valid_dbp = np.isfinite(diastolic) & (diastolic > 0) & ~np.isin(diastolic, [993, 999])
    impossible = valid_sbp & valid_dbp & (systolic <= diastolic)
    pair = valid_sbp & valid_dbp & ~impossible
    n = pair.sum(axis=1)
    for name, array in [("sbp", systolic), ("dbp", diastolic)]:
        data[name] = np.divide(np.where(pair, array, 0).sum(axis=1), n,
                               out=np.full(len(n), np.nan), where=n > 0)
    return data[["sbp", "dbp"]]


def load_charls():
    reader = SourceReader()
    sample = reader.read(WAVE / "Sample_Infor.dta", KEYS + ["crosssection", "died", "iyear", "imonth"])
    base = sample.loc[sample.died.eq(0).fillna(False)].copy()
    modules = [
        ("Demographic_Background", "demo", DEMO),
        ("Health_Status_and_Functioning", "health", ["xrgender", "zda008_1_", "da008_1_"] + HT_RX
         + [f"{prefix}{i}_" for i in DISEASES.values() for prefix in HC_PREFIXES]),
        ("Weights", "weights", ["INDV_weight_ad2", "Biomarker_weight"]),
        ("Biomarker", "biomarker", BP_FIELDS),
            ]
    for filename, label, fields in modules:
        base = reader.merge(base, reader.read(WAVE / (filename + ".dta"), KEYS + fields), label)
    psu = reader.read(PSU_PATH, ["communityID", "versionID", "province", "urban_nbs"], primary_key="communityID")
    province_to_region = {p: name for name, provinces in REGION_PROVINCES.items() for p in provinces}
    unknown = set(psu.province.unique()) - set(province_to_region)
    assert not unknown, f"Unmapped province names: {unknown}"
    psu["region"] = psu.province.map(province_to_region)
    base = base.merge(psu.drop(columns="versionID"), how="left", on="communityID", validate="many_to_one", indicator="_link")
    base.drop(columns="_link", inplace=True)
    base["urban"] = value_code(base.urban_nbs, {0: 0, 1: 1})
    base["age"] = build_age(base)
    sex_demo = value_code(base.ba000_w2_3, {1: 1, 2: 2})
    sex_health = value_code(base.xrgender, {1: 1, 2: 2})
    sex_diff = sex_demo.notna() & sex_health.notna() & sex_demo.ne(sex_health)
    base["sex"] = sex_demo.combine_first(sex_health).mask(sex_diff)

    for name, i in DISEASES.items():
        base[name] = diagnosis(base, i)
    self_ht = value_code(base.da008_1_, {1: 1, 2: 0, 3: 0})
    # Option 3 is outside the self-diagnosis route in DA011.
    htn_entry = three_or(base.known_hypertension, self_ht)
    base["antiht"] = medication(base, htn_entry, HT_RX)
    base["cvd"] = three_or(base.heart, base.stroke)
    base[["sbp", "dbp"]] = blood_pressure(base)

    for col, field in [("w_bio", "Biomarker_weight"), ("w_ind", "INDV_weight_ad2")]:
        w = pd.to_numeric(base[field], errors="coerce")
        base[col] = w.where(positive_weight(w))
    return base
