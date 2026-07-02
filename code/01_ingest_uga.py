"""01_ingest_uga.py — Uganda UNPS 2009-10 + 2019-20 -> harmonized tables.

PIP anchors 2009c and 2019c (UNHS/UNPS lineage). The 2005-06 baseline on
disk has NO constructed consumption aggregate (pov file starts 2009) —
UNHS 2005-06 pov module added to the backfill list (manual-steps §10).

  2009: pov2009_10.dta (hhid, urban, hsize_m, nrrexp30 = nominal monthly
        hh expenditure) + 2009_GSEC1.dta (wgt09, panel weights w/ splits)
        + 2009_GSEC2.dta roster (h2q8 age; filtered to current members).
  2019: pov2019_20.dta (hhid, urban, hsize, nrrexp30) + HH/gsec1.dta
        (wgt cross-sectional) + HH/gsec2.dta (h2q8).

Welfare = nrrexp30 (household total, nominal — scale dies in PIP anchor).
The pov files' own 'welfare' var is per-adult-equivalent — NOT used.

Output: data/clean/hh_uga_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uga"
CLEAN = ROOT / "data" / "clean"
U19 = RAW / "unps2019" / "UGA_2019_UNPS_v03_M_STATA14"


def _finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"UGA {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc exp "
          f"USh{np.average(out.welfare/out.n_members, weights=pw):,.0f}/mo")
    return out


def _key(s: pd.Series) -> pd.Series:
    """Normalize hhid: pov files store '1013000201' as float64 -> int -> str."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("Int64").astype(str)
    return s.astype(str).str.strip()


def _build(pov, g1, roster, year):
    """pov: hhid/urban/hsize/welfare; g1: hhid/weight; roster: hhid/age."""
    a = pd.to_numeric(roster.age, errors="coerce").where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=_key(roster.hhid)).groupby(level=0)
    kids = pd.DataFrame({"n_roster": g._o.size(), "n_kids": g._k.sum()})

    base = (pov.assign(hhid=_key(pov.hhid))
            .merge(g1.assign(hhid=_key(g1.hhid)),
                   on="hhid", how="inner", validate="1:1")
            .set_index("hhid"))
    df = base.join(kids, how="left")
    match = (df.n_roster - df.n_members).abs().le(0).mean()
    print(f"  [{year}] pov x gsec1 {len(base):,}; roster==hsize {match:.3f}")
    # roster counts can exceed hsize (panel rosters keep leavers) — kids
    # capped at official size
    df["n_kids"] = df[["n_kids", "n_members"]].min(axis=1)
    return _finalize(df, year)


def ingest_2009():
    pov = pd.read_stata(RAW / "unps2005" / "2009" / "pov2009_10.dta",
                        convert_categoricals=False,
                        columns=["hhid", "urban", "hsize_m", "nrrexp30"])
    pov = pov.rename(columns={"hsize_m": "n_members", "nrrexp30": "welfare"})
    pov["urban"] = (pd.to_numeric(pov.urban, errors="coerce") == 1).astype(int)
    g1 = pd.read_stata(RAW / "unps2005" / "2009" / "2009_GSEC1.dta",
                       convert_categoricals=False, columns=["HHID", "wgt09"])
    g1 = g1.rename(columns={"HHID": "hhid", "wgt09": "weight"})
    r = pd.read_stata(RAW / "unps2005" / "2009" / "2009_GSEC2.dta",
                      convert_categoricals=False,
                      columns=["HHID", "h2q8", "h2q7"])
    # h2q7 residential status 1/2 = usual member present/absent — matches
    # hsize_m ("usual members present/absent") best (.785 exact; residual
    # is the pov-file 2010/11 id-vintage mismatch, kids capped at size)
    r = r[pd.to_numeric(r.h2q7, errors="coerce").isin([1, 2])]
    r = r.rename(columns={"HHID": "hhid", "h2q8": "age"})
    return _build(pov, g1, r, 2009)


def ingest_2019():
    pov = pd.read_stata(U19 / "pov2019_20.dta", convert_categoricals=False,
                        columns=["hhid", "urban", "hsize", "nrrexp30"])
    pov = pov.rename(columns={"hsize": "n_members", "nrrexp30": "welfare"})
    pov["urban"] = (pd.to_numeric(pov.urban, errors="coerce") == 1).astype(int)
    g1 = pd.read_stata(U19 / "HH" / "gsec1.dta", convert_categoricals=False,
                       columns=["hhid", "wgt"])
    g1 = g1.rename(columns={"wgt": "weight"})
    r = pd.read_stata(U19 / "HH" / "gsec2.dta", convert_categoricals=False,
                      columns=["hhid", "h2q8", "h2q7"])
    # h2q7 residential status: 1 = usual member present (keep 1/2 + NaN)
    r = r[(pd.to_numeric(r.h2q7, errors="coerce").isin([1, 2])) | r.h2q7.isna()]
    r = r.rename(columns={"h2q8": "age"})
    return _build(pov, g1, r, 2019)


INGEST = {2009: ingest_2009, 2019: ingest_2019}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_uga_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
