"""01_ingest_nga.py — Nigeria GHS-Panel / NLSS -> harmonized household tables.

Waves: GHS-Panel Wave 1 2010-11 (PIP 2010 = GHSP-W1) and NLSS 2018-19
(PIP 2018 = LSS, PIP's official source). Both ship World Bank-constructed
consumption aggregates — no aggregate construction needed.

  2010: cons_agg_wave1_visit2.dta (post-harvest visit; totcons annual,
        hhweight, rururb 1=urban 0=rural, hhsize) + roster
        sect1_harvestw1.dta (s1q4 = age; s1q5 is SEX — explorer's s1q5
        guess was wrong).
  2018: Household/totcons.dta (totcons_adj annual, wt_final, sector
        1=urban 2=rural, hhsize) + Household/sect1_roster.dta
        (s01q04a = age in years).

  2022 (NLSS 2022-23, aggregate BUILT here — NBS PUF ships modules only):
        welfare (annual N) =
          food: sect06b 7-day consumed kg (s6bq2a x s6bq2_cvn) valued at
            unit price from the most-recent-purchase questions (s6bq8 /
            (s6bq7a x s6bq7_cvn)), row price first, then item x sector
            median, then item national median; x 365/7
          + meals out: sect06a s6aq2 x 365/7
          + nonfood: sect07 7-day s7q2 x 365/7, 30-day s7q4 x 365/30,
            12-month s7q6 x 1.
        Weights/hhsize: NLSS_Weights.dta; roster sect01 (s1q4a age);
        urban = sector==1. No spatial deflation (PIP anchoring owns the
        level; within-survey ranking is the object).

GHS-W5 2023-24 is on disk but has NO constructed aggregate and PIP 2022
uses NLSS 2022-23 — W5 stays deferred. Kids = roster members aged 0-17.

Output: data/clean/hh_nga_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nga"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _build(roster, age_col, agg, w_col, cons_col, urban, year):
    roster["_hh"] = roster.hhid.astype(str).str.strip()
    age = _num(roster[age_col]).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_age": age, "_k": (age <= 17).astype(int).to_numpy()},
                     index=roster._hh).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._age.size(), "n_kids": g._k.sum()})

    agg["_hh"] = agg.hhid.astype(str).str.strip()
    hh = agg.set_index("_hh")
    df = kids.join(pd.DataFrame({
        "weight": _num(hh[w_col]), "welfare": _num(hh[cons_col]),
        "urban": urban(hh).astype(int), "hhsize": _num(hh.hhsize)}),
        how="inner").reset_index(drop=True)
    match = len(df) / len(hh)
    szchk = (df.n_members - df.hhsize).abs().le(0).mean()
    print(f"  [{year}] agg hh matched to roster: {match:.3f}; "
          f"roster size == hhsize: {szchk:.3f}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["hhid"] = df.index.astype(str)
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"NGA {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.0f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc cons "
          f"N{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def ingest_2010():
    roster = pd.read_stata(
        RAW / "ghs2010" / "Post Harvest Wave 1" / "Household" /
        "sect1_harvestw1.dta", convert_categoricals=False)
    agg = pd.read_stata(RAW / "ghs2010" / "cons_agg_wave1_visit2.dta",
                        convert_categoricals=False)
    return _build(roster, "s1q4", agg, "hhweight", "totcons",
                  lambda h: _num(h.rururb) == 1, 2010)


def ingest_2018():
    roster = pd.read_stata(RAW / "nlss2018" / "Household" / "sect1_roster.dta",
                           convert_categoricals=False)
    agg = pd.read_stata(RAW / "nlss2018" / "Household" / "totcons.dta",
                        convert_categoricals=False)
    return _build(roster, "s01q04a", agg, "wt_final", "totcons_adj",
                  lambda h: _num(h.sector) == 1, 2018)


def ingest_2022():
    base = RAW / "nlss2022"
    Y_W = 365.0 / 7.0
    Y_M = 365.0 / 30.0

    f = pd.read_stata(base / "2022nlss_sect06b_food_cons.dta",
                      convert_categoricals=False,
                      columns=["hhid", "item_cd", "sector", "s6bq2a",
                               "s6bq2_cvn", "s6bq7a", "s6bq7_cvn", "s6bq8"])
    kg = _num(f.s6bq2a) * _num(f.s6bq2_cvn)
    pkg = _num(f.s6bq8) / (_num(f.s6bq7a) * _num(f.s6bq7_cvn))
    pkg = pkg.replace([np.inf, -np.inf], np.nan)
    f = f.assign(_kg=kg, _pkg=pkg)
    med_is = f.groupby(["item_cd", "sector"])._pkg.transform("median")
    med_i = f.groupby("item_cd")._pkg.transform("median")
    price = f._pkg.fillna(med_is).fillna(med_i)
    food = (f._kg.fillna(0) * price.fillna(0) * Y_W).groupby(
        f.hhid.astype(str)).sum()
    priced = ((f._kg > 0) & price.notna()).sum() / max((f._kg > 0).sum(), 1)
    print(f"  [2022] food rows priced: {priced:.3f}")

    mo = pd.read_stata(base / "2022nlss_sect06a_meals_outside.dta",
                       convert_categoricals=False, columns=["hhid", "s6aq2"])
    meals = (_num(mo.s6aq2).fillna(0) * Y_W).groupby(mo.hhid.astype(str)).sum()

    parts = [food, meals]
    for fn, col, mult in [("2022nlss_sect07_7day.dta", "s7q2", Y_W),
                          ("2022nlss_sect07_30day.dta", "s7q4", Y_M),
                          ("2022nlss_sect07_12month.dta", "s7q6", 1.0)]:
        d = pd.read_stata(base / fn, convert_categoricals=False,
                          columns=["hhid", col])
        parts.append((_num(d[col]).fillna(0) * mult).groupby(
            d.hhid.astype(str)).sum())

    w = pd.read_stata(base / "NLSS_Weights.dta", convert_categoricals=False,
                      columns=["hhid", "hhsize", "weight", "sector"])
    hh = pd.DataFrame({
        "weight": _num(w.weight).to_numpy(),
        "urban": (_num(w.sector) == 1).astype(int).to_numpy(),
        "hhsize": _num(w.hhsize).to_numpy()},
        index=w.hhid.astype(str))
    hh["welfare"] = sum(p.reindex(hh.index).fillna(0) for p in parts)

    roster = pd.read_stata(base / "2022nlss_sect01_roster.dta",
                           convert_categoricals=False,
                           columns=["hhid", "s1q4a"])
    age = _num(roster.s1q4a).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (age <= 17).astype(int).to_numpy()},
                     index=roster.hhid.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    df = kids.join(hh, how="inner")
    print(f"  [2022] matched {len(df):,} of {len(hh):,}; roster==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"NGA 2022: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.0f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc cons "
          f"N{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


INGEST = {2010: ingest_2010, 2018: ingest_2018, 2022: ingest_2022}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        try:
            out = INGEST[year]()
            out.to_parquet(CLEAN / f"hh_nga_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"NGA {year} FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
