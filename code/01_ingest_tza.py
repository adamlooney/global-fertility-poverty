"""01_ingest_tza.py — Tanzania HBS 2011-12 + 2017-18 -> harmonized tables.

PIP anchors 2011c and 2018c (HBS = PIP's source; 2017-18 wave anchors to
the PIP 2018 row). HBS 2000-01 is on disk as unlabeled SPSS EXPORT*
modules — deferred. NPS panel waves skipped.

  2011: consaggr.sav is MEMBER-level with household consumption attached —
        one file gives everything: hhid, memid, Q04 = age, weight,
        AECONS (price-adjusted consumption per adult equivalent) x aeq =
        deflated household total, LOC (1=Dar es Salaam, 2=other urban,
        3=rural -> urban = {1,2}).
  2017: "HBS 2017-18 _Final_Individual_Data.dta" roster (HHID, calc_age)
        + "HBS_2017-18 Consumption Aggregate..." (HHID, weight, hhsize,
        aecd x aeq = deflated household total, clustertype 2=urban).

Output: data/clean/hh_tza_{year}.parquet + validation prints.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "tza"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _finalize(df, year, cur="TSh"):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"TZA {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc cons "
          f"{cur}{np.average(out.welfare/out.n_members, weights=pw):,.0f}/mo")
    return out


def ingest_2011():
    d, _ = pyreadstat.read_sav(str(RAW / "hbs2011" / "consaggr.sav"),
                               usecols=["hhid", "Q04", "LOC", "weight",
                                        "AECONS", "aeq"])
    a = _num(d.Q04).where(lambda x: x <= 120, np.nan)
    key = d.hhid.astype(str)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy(),
                      "_w": _num(d.weight).to_numpy(),
                      "_wel": (_num(d.AECONS) * _num(d.aeq)).to_numpy(),
                      # LOC weighted shares: 1=20%, 2=67%, 3=13% -> 2=RURAL
                      "_u": (_num(d.LOC) != 2).astype(int).to_numpy()},
                     index=key).groupby(level=0)
    df = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum(),
                       "weight": g._w.first(), "welfare": g._wel.first(),
                       "urban": g._u.first()})
    return _finalize(df, 2011)


def ingest_2017():
    ind_f = glob.glob(str(RAW / "hbs2017" / "*" / "HBS*Final_Individual_Data.dta"))[0]
    ind = pd.read_stata(ind_f, convert_categoricals=False,
                        columns=["HHID", "calc_age"])
    a = _num(ind.calc_age).where(lambda x: x <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=ind.HHID.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})

    agg_f = glob.glob(str(RAW / "hbs2017" / "*" /
                          "HBS*Consumption Aggregate*.dta"))[0]
    p = pd.read_stata(agg_f, convert_categoricals=False,
                      columns=["HHID", "weight", "hhsize", "aecd", "aeq",
                               "clustertype"])
    p = p.drop_duplicates("HHID")
    base = pd.DataFrame({
        "weight": _num(p.weight).to_numpy(),
        "welfare": (_num(p.aecd) * _num(p.aeq)).to_numpy(),
        "urban": (_num(p.clustertype) == 2).astype(int).to_numpy(),
        "hhsize": _num(p.hhsize).to_numpy()},
        index=p.HHID.astype(str))
    df = kids.join(base, how="inner")
    print(f"  [2017] matched {len(df)/len(p):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2017)


INGEST = {2011: ingest_2011, 2017: ingest_2017}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_tza_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
