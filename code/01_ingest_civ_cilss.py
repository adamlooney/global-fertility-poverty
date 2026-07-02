"""01_ingest_civ_cilss.py — Côte d'Ivoire CILSS 1985/1986/1987 (first LSMS).

Extends CIV (EHCVM 2018/2021 in 01_ingest_ehcvm.py) back 33 years.
Each wave ships CONSTRUCTED aggregates (converted from pre-v105 Stata):
  hhexp{yy}.dta  : clust+nh key, hhexp = total annual hh expenditure
                   (food + farm/nonfarm home consumption + other +
                   remittances + imputed wage in kind), hhsize5,
                   reg = FIVE REGIONS (1 Abidjan, 2 Other Cities,
                   3-5 East Forest/West Forest/Savannah — ordering
                   verified by pc-exp medians) -> urban = reg <= 2
                   (43% of hh, ~CIV 1985 urban share).
  weight{yy}.dta : allwaitn (normalized to mean 1 — CILSS is close to
                   self-weighting; relative weights suffice post-anchor).
Roster = f01a.dta (agey, memb==1 filter).

PIP anchors 1985c/1986c/1987c (CILSS = PIP's source). Wave 4 (1988-89)
not downloaded. NOTE for the runner: the 1987->2018 pair spans 31 years —
present CIV as two episodes (1985-87, 2018-21) in the paper, not one
chained number.

Output: data/clean/hh_civ_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "civ"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def ingest(year):
    yy = str(year)[-2:]
    base = RAW / f"cilss{year}" / "converted"
    e = pd.read_stata(base / f"hhexp{yy}.dta", convert_categoricals=False)
    w = pd.read_stata(base / f"weight{yy}.dta", convert_categoricals=False,
                      columns=["clust", "nh", "allwaitn"])
    hh = e.merge(w, on=["clust", "nh"], how="left", validate="1:1")
    key = (hh.clust.astype("Int64").astype(str) + "_"
           + hh.nh.astype("Int64").astype(str))
    szcol = [c for c in hh.columns if c.startswith("hhsize")][0]
    base_df = pd.DataFrame({
        "welfare": _num(hh.hhexp).to_numpy(),
        "weight": _num(hh.allwaitn).fillna(1.0).to_numpy(),
        "urban": (_num(hh.reg) <= 2).astype(int).to_numpy(),
        "hhsize5": _num(hh[szcol]).to_numpy()},
        index=key)

    r = pd.read_stata(base / "f01a.dta", convert_categoricals=False,
                      columns=["clust", "nh", "agey", "memb"])
    r = r[_num(r.memb) == 1]
    a = _num(r.agey).where(lambda x: x <= 120)
    rkey = (r.clust.astype("Int64").astype(str) + "_"
            + r.nh.astype("Int64").astype(str))
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=rkey).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    df = kids.join(base_df, how="inner")
    print(f"  [{year}] matched {len(df):,} of {len(base_df):,}; "
          f"roster==hhsize5 {(df.n_members - df.hhsize5).abs().le(0).mean():.3f}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"CIV {year}: {len(out):,} households (rel. weights) | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc exp "
          f"CFA{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or [1985, 1986, 1987]
    for year in only:
        out = ingest(year)
        out.to_parquet(CLEAN / f"hh_civ_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
