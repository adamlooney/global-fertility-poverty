"""01_ingest_gha.py — Ghana GLSS3 1991-92 + GLSS5 2005-06 + GLSS7 2016-17.

PIP anchors 1991c, 2005c, 2016c (GLSS = PIP's source).

  1991 (added 2026-06-12, backfill batch): WB SHIP-harmonized GLSS3
        (the GSS NADA copy holds community modules only). Same schema as
        Ethiopia SHIP: GHA_1991_H.dta (HID, WTA_HH, HHSIZE, PCEXPDR =
        real regionally-adjusted pc expenditure -> x HHSIZE; RURURB
        2=urban, 35% of hh) + GHA_1991_I.dta roster (HID, AGEY).
        NOTE: GLSS3 is SELF-WEIGHTING — WTA_HH == 1 for all 4,523 hh, so
        the weighted-pop check reads ~20k persons (sample size), not the
        national total. Ranks + PIP anchoring are unaffected (IFLS
        precedent).
  2005: pov_gh5.dta aggregate (clust+nh key, hhsize, weight, `welfare` =
        real per-capita welfare -> x hhsize; loc2 1=urban 2=rural) +
        sec1.dta roster (s1q5y age, 0% missing).
  2016: 18_GHA_POV_2017_GLSS7.dta (hid key, WTA_S weight, hhsize,
        `welfare` real pc -> x hhsize; rururb 1=urban 2=rural) +
        g7sec1.dta roster (hid, s1q5y). Files live inside
        g7aggregates.zip / g7PartA_upd.zip -> extracted/ (done once).

Output: data/clean/hh_gha_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "gha"
CLEAN = ROOT / "data" / "clean"
G7 = RAW / "glss2017" / "GLSS7stata" / "g7stata" / "extracted"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _kids(roster, key, age):
    a = _num(roster[age]).where(lambda x: x <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=key).groupby(level=0)
    return pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})


def _finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"GHA {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc welfare "
          f"{np.average(out.welfare/out.n_members, weights=pw):,.0f}")
    return out


def ingest_1991():
    ship = RAW / "glss1991_ship"
    r = pd.read_stata(ship / "GHA_1991_I.dta", convert_categoricals=False,
                      columns=["HID", "AGEY"])
    kids = _kids(r, r.HID.astype(str).str.strip(), "AGEY")
    p = pd.read_stata(ship / "GHA_1991_H.dta", convert_categoricals=False,
                      columns=["HID", "HHSIZE", "WTA_HH", "PCEXPDR", "RURURB"])
    base = pd.DataFrame({
        "weight": _num(p.WTA_HH).to_numpy(),
        "welfare": (_num(p.PCEXPDR) * _num(p.HHSIZE)).to_numpy(),
        "urban": (_num(p.RURURB) == 2).astype(int).to_numpy(),
        "hhsize": _num(p.HHSIZE).to_numpy()},
        index=p.HID.astype(str).str.strip())
    df = kids.join(base, how="inner")
    print(f"  [1991] matched {len(df)/len(p):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 1991)


def ingest_2005():
    r = pd.read_stata(RAW / "glss2005" / "GLSS5-Data" / "stata" / "parta" / "sec1.dta",
                      convert_categoricals=False, columns=["clust", "nh", "s1q5y"])
    key = r.clust.astype("Int64").astype(str) + "_" + r.nh.astype("Int64").astype(str)
    kids = _kids(r, key, "s1q5y")
    p = pd.read_stata(RAW / "glss2005" / "GLSS5-Data" / "stata" / "aggregates" / "pov_gh5.dta",
                      convert_categoricals=False,
                      columns=["clust", "nh", "hhsize", "weight", "welfare", "loc2"])
    base = pd.DataFrame({
        "weight": _num(p.weight).to_numpy(),
        "welfare": (_num(p.welfare) * _num(p.hhsize)).to_numpy(),
        "urban": (_num(p.loc2) == 1).astype(int).to_numpy(),
        "hhsize": _num(p.hhsize).to_numpy()},
        index=p.clust.astype("Int64").astype(str) + "_"
        + p.nh.astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [2005] matched {len(df)/len(p):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2005)


def ingest_2016():
    r = pd.read_stata(G7 / "g7sec1.dta", convert_categoricals=False,
                      columns=["hid", "s1q5y"])
    # hid is a STRING key like '70001/01' — do not cast numeric
    kids = _kids(r, r.hid.astype(str).str.strip(), "s1q5y")
    p = pd.read_stata(G7 / "18_GHA_POV_2017_GLSS7.dta", convert_categoricals=False,
                      columns=["hid", "hhsize", "WTA_S", "welfare", "rururb"])
    base = pd.DataFrame({
        "weight": _num(p.WTA_S).to_numpy(),
        "welfare": (_num(p.welfare) * _num(p.hhsize)).to_numpy(),
        "urban": (_num(p.rururb) == 1).astype(int).to_numpy(),
        "hhsize": _num(p.hhsize).to_numpy()},
        index=p.hid.astype(str).str.strip())
    df = kids.join(base, how="inner")
    print(f"  [2016] matched {len(df)/len(p):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2016)


INGEST = {1991: ingest_1991, 2005: ingest_2005, 2016: ingest_2016}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_gha_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
