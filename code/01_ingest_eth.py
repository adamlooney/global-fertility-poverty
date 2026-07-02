"""01_ingest_eth.py — Ethiopia SHIP (HICES) + ESS -> harmonized household tables.

Chain: SHIP 1999-2000 (PIP 1999, HICES = PIP's source), SHIP 2004-05
(PIP 2004), ESS3 2015-16 (PIP 2015 — same year as HICES 2015-16 but a
DIFFERENT survey; survey-mismatch caveat like Indonesia/IFLS), ESS5
2021-22 (PIP 2021 = HCES 2021-22; same caveat).

Skipped: ESS1 2011-12 (rural + small towns only — not nationally
representative), ESS2 2013 / ESS4 2018 (no close PIP anchor year).

  SHIP:  ETH_{y}_I_P.dta roster (HID_P, AGEY) + ETH_{y}_H_P.dta
         (PCEXP x HHSIZE = household consumption, WTA_HH, RURURB).
         The explorer agent missed the I_P file — it has AGEY, 0% missing.
  ESS3:  sect1_hh_w3 roster (household_id2, hh_s1q04a age; 14% null ages
         are panel leavers/movers — counted as members, not kids) +
         cons_agg_w3 (total_cons_ann, hh_size, pw_w3, rural 1=rural
         2=small town 3=large town -> urban = {2,3}).
  ESS5:  sect1_hh_w5 roster (household_id, s1q03a age) + cons_agg_w5
         (total_cons_ann, hh_size, pw_w5, saq14 1=rural 2=urban).

Output: data/clean/hh_eth_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eth"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _kids(roster, key, age_col):
    age = _num(roster[age_col]).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_age": 1, "_k": (age <= 17).astype(int).to_numpy()},
                     index=roster[key].astype(str).str.strip()).groupby(level=0)
    return pd.DataFrame({"n_members": g._age.size(), "n_kids": g._k.sum()})


def _finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"ETH {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.0f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc cons "
          f"Br{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def ingest_ship(year):
    d = RAW / f"ship{year}"
    ind = pd.read_stata(d / f"ETH_{year}_I_P.dta", convert_categoricals=False,
                        columns=["HID_P", "AGEY"])
    hh = pd.read_stata(d / f"ETH_{year}_H_P.dta", convert_categoricals=False,
                       columns=["HID_P", "PCEXP", "HHSIZE", "WTA_HH", "RURURB"])
    kids = _kids(ind, "HID_P", "AGEY")
    hh["_hh"] = hh.HID_P.astype(str).str.strip()
    base = pd.DataFrame({
        "weight": _num(hh.WTA_HH).to_numpy(),
        "welfare": (_num(hh.PCEXP) * _num(hh.HHSIZE)).to_numpy(),
        "urban": (_num(hh.RURURB) == 2).astype(int).to_numpy(),
        "hhsize": _num(hh.HHSIZE).to_numpy()}, index=hh._hh)
    df = kids.join(base, how="inner")
    szchk = (df.n_members - df.hhsize).abs().le(0).mean()
    urbshare = np.average(df.urban, weights=df.weight)
    if urbshare > 0.5:   # RURURB coding flip guard (1=urban in some SHIPs)
        print(f"  [{year}] WARNING urban share {urbshare:.2f} — check RURURB coding")
    print(f"  [{year}] roster size == HHSIZE: {szchk:.3f}")
    return _finalize(df, year)


def ingest_ess(year, rfile, key, age_col, cfile, wcol, urban_fn, member_col=None):
    roster = pd.read_stata(rfile, convert_categoricals=False)
    agg = pd.read_stata(cfile, convert_categoricals=False)
    if member_col and member_col in roster.columns:
        mem = _num(roster[member_col])
        keep = mem.isin([1]) | mem.isna()      # 1 = still a member; NaN = not asked
        print(f"  [{year}] member filter ({member_col}==1 or n/a): "
              f"kept {keep.mean():.1%}")
        roster = roster[keep]
    kids = _kids(roster, key, age_col)
    agg["_hh"] = agg[key].astype(str).str.strip()
    base = pd.DataFrame({
        "weight": _num(agg[wcol]).to_numpy(),
        "welfare": _num(agg.total_cons_ann).to_numpy(),
        "urban": urban_fn(agg).astype(int).to_numpy(),
        "hhsize": _num(agg.hh_size).to_numpy()}, index=agg._hh)
    df = kids.join(base, how="inner")
    match = len(df) / len(agg)
    szchk = (df.n_members - df.hhsize).abs().le(1).mean()
    print(f"  [{year}] agg matched: {match:.3f}; roster size within 1 of "
          f"hh_size: {szchk:.3f}")
    return _finalize(df, year)


def ingest_2015():
    return ingest_ess(
        2015, RAW / "ess2015" / "Household" / "sect1_hh_w3.dta",
        "household_id2", "hh_s1q04a", RAW / "ess2015" / "cons_agg_w3.dta",
        "pw_w3", lambda a: _num(a.rural).isin([2, 3]), member_col="hh_s1q04c")


def ingest_2021():
    return ingest_ess(
        2021, RAW / "ess2021" / "sect1_hh_w5.dta",
        "household_id", "s1q03a", RAW / "ess2021" / "cons_agg_w5.dta",
        "pw_w5", lambda a: _num(a.saq14) == 2, member_col="s1q05")


INGEST = {1999: lambda: ingest_ship(2000), 2004: lambda: ingest_ship(2004),
          2015: ingest_2015, 2021: ingest_2021}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        try:
            out = INGEST[year]()
            out.to_parquet(CLEAN / f"hh_eth_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"ETH {year} FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
