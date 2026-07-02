"""01_ingest_mwi.py — Malawi IHS2 2004-05 + IHS5 2019-20 -> harmonized tables.

PIP anchors 2004c and 2019c (IHS = PIP's source).
  2004: ihs2_pov.dta one-stop (case_id, reside urban dummy, hhwght,
        hhsize, rexpagg = total real annual hh expenditure) +
        ihs2_individ.dta roster (case_id, age).
  2019: ihs5_consumption_aggregate.dta (case_id, urban, hh_wgt, hhsize,
        rexpagg) + HH_MOD_B.dta roster (case_id, hh_b05a age visit 1).

Output: data/clean/hh_mwi_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mwi"
CLEAN = ROOT / "data" / "clean"


def _finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"MWI {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc cons "
          f"MK{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def _build(hh, roster, year, urban_vals):
    a = pd.to_numeric(roster.age, errors="coerce").where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=roster.hhid.astype(str).str.strip()).groupby(level=0)
    kids = pd.DataFrame({"n_roster": g._o.size(), "n_kids": g._k.sum()})
    base = pd.DataFrame({
        "welfare": pd.to_numeric(hh.welfare, errors="coerce").to_numpy(),
        "weight": pd.to_numeric(hh.weight, errors="coerce").to_numpy(),
        "n_members": pd.to_numeric(hh.n_members, errors="coerce").to_numpy(),
        "urban": pd.to_numeric(hh.urban, errors="coerce").isin(urban_vals)
        .astype(int).to_numpy()},
        index=hh.hhid.astype(str).str.strip())
    df = base.join(kids, how="left")
    match = (df.n_roster - df.n_members).abs().le(0).mean()
    print(f"  [{year}] hh {len(base):,}; roster==hhsize {match:.3f}")
    df["n_kids"] = df[["n_kids", "n_members"]].min(axis=1)
    return _finalize(df, year)


def ingest_2004():
    hh = pd.read_stata(RAW / "ihs2004" / "ihs2_pov.dta",
                       convert_categoricals=False,
                       columns=["case_id", "reside", "hhwght", "hhsize",
                                "rexpagg"])
    hh = hh.rename(columns={"case_id": "hhid", "reside": "urban",
                            "hhwght": "weight", "hhsize": "n_members",
                            "rexpagg": "welfare"})
    r = pd.read_stata(RAW / "ihs2004" / "ihs2_individ.dta",
                      convert_categoricals=False, columns=["case_id", "age"])
    r = r.rename(columns={"case_id": "hhid"})
    # reside raw codes: 1=Rural (9,840), 0=Urban (1,440)
    return _build(hh, r, 2004, urban_vals=[0])


def ingest_2019():
    hh = pd.read_stata(RAW / "ihs2019" / "ihs5_consumption_aggregate.dta",
                       convert_categoricals=False,
                       columns=["case_id", "urban", "hh_wgt", "hhsize",
                                "rexpagg"])
    hh = hh.rename(columns={"case_id": "hhid", "hh_wgt": "weight",
                            "hhsize": "n_members", "rexpagg": "welfare"})
    r = pd.read_stata(RAW / "ihs2019" / "HH_MOD_B.dta",
                      convert_categoricals=False,
                      columns=["case_id", "hh_b05a"])
    r = r.rename(columns={"case_id": "hhid", "hh_b05a": "age"})
    return _build(hh, r, 2019, urban_vals=[1])


INGEST = {2004: ingest_2004, 2019: ingest_2019}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_mwi_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
