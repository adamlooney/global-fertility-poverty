"""01_ingest_rwa.py — Rwanda EICV1 2000-01 + EICV5 2016-17 + EICV7 2023-24.

PIP anchors 2000c, 2016c, 2023c (EICV = PIP's source).

  2000 (aggregate BUILT here — no constructed file on disk; added
        2026-06-12 per coverage clock, 8.1pp of the kids-share decline
        was pre-2016): welfare = food purchases + own-consumption +
        nonfood, all annual:
          - s9_expen_food / s9_expen_nonfood_3: NISR's own item-level
            annualized `depann` (uniform x365/30 of the visit diary),
            summed per key;
          - s8_own_cons: visit quantities (s8kq4-13) x unit value
            (s8kq15), x365/30 (same diary window as food);
          - s9_expen_nonfood_1: s9a1q3 (12-month recall, infrequent);
          - s9_expen_nonfood_2: s9a2q3 x12 (monthly recall).
        s9_expen_other has no values (fuel availability) — skipped.
        Weight = HH_WT from eicv1_remap_weights.sav; urban = milieu==1
        (18% of hh ~ Census 2002); roster = s1_demographics S1Q3A.
        The merged official `quintile`/`nivpauv` columns in the food file
        validate the built ranking (Spearman printed).
  2016: EICV5_Poverty_file.dta (hhid, cons1 = total consumption, member =
        hh size, weight, ur 1=urban 2=rural) + Person file (hhid, s1q3y).
  2023: Cross_Section/CS_EICV7_poverty_file.dta (same schema) +
        CS_S0_..._Person.dta (hhid, s1q3y).

Output: data/clean/hh_rwa_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "rwa"
CLEAN = ROOT / "data" / "clean"

FILES = {
    2016: (RAW / "eicv2016" / "EICV5_Poverty_file.dta",
           RAW / "eicv2016" / "cs_S1_S2_S3_S4_S6A_S6E_Person.dta"),
    2023: (RAW / "eicv2023" / "Cross_Section" / "CS_EICV7_poverty_file.dta",
           RAW / "eicv2023" / "Cross_Section" /
           "CS_S0_S1_S2_S3_S4_S6A_S6B_S6C_Person.dta"),
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _sav(name, cols=None):
    df, _ = pyreadstat.read_sav(str(RAW / "eicv2000" / "Data" / name),
                                usecols=cols)
    return df


def _kstr(s):
    return _num(s).astype("Int64").astype(str)


def ingest_2000():
    ANNUAL = 365.0 / 30.0  # NISR's depann/deptot factor, verified exact

    food = _sav("s9_expen_food.sav",
                ["key", "depann", "taille", "milieu", "quintile"])
    fagg = (food.assign(k=_kstr(food.key)).groupby("k")
            .agg(food=("depann", "sum"), taille=("taille", "first"),
                 milieu=("milieu", "first"), quintile=("quintile", "first")))

    nf1 = _sav("s9_expen_nonfood_1.sav", ["key", "s9a1q3"])
    nf1a = _num(nf1.s9a1q3).fillna(0).groupby(_kstr(nf1.key)).sum()
    nf2 = _sav("s9_expen_nonfood_2.sav", ["key", "s9a2q3"])
    nf2a = (_num(nf2.s9a2q3).fillna(0) * 12.0).groupby(_kstr(nf2.key)).sum()
    nf3 = _sav("s9_expen_nonfood_3.sav", ["key", "depann"])
    nf3a = _num(nf3.depann).fillna(0).groupby(_kstr(nf3.key)).sum()

    own = _sav("s8_own_cons.sav",
               ["key"] + [f"s8kq{i}" for i in range(4, 14)] + ["s8kq15"])
    qty = sum(_num(own[f"s8kq{i}"]).fillna(0) for i in range(4, 14))
    ownv = (qty * _num(own.s8kq15).fillna(0) * ANNUAL).groupby(
        _kstr(own.key)).sum()

    w = _sav("eicv1_remap_weights.sav", ["KEY", "HH_WT"])
    wt = _num(w.HH_WT).groupby(_kstr(w.KEY)).first()

    hh = fagg.join(nf1a.rename("nf1"), how="left") \
             .join(nf2a.rename("nf2"), how="left") \
             .join(nf3a.rename("nf3"), how="left") \
             .join(ownv.rename("own"), how="left") \
             .join(wt.rename("weight"), how="inner")
    hh[["nf1", "nf2", "nf3", "own"]] = hh[["nf1", "nf2", "nf3", "own"]].fillna(0)
    hh["welfare"] = hh.food + hh.nf1 + hh.nf2 + hh.nf3 + hh.own
    hh["urban"] = (_num(hh.milieu) == 1).astype(int)

    r = _sav("s1_demographics.sav", ["KEY", "S1Q3A"])
    a = _num(r.S1Q3A).where(lambda x: x <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=_kstr(r.KEY)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    df = kids.join(hh, how="inner")

    # validation: built ranking vs official quintile (merged into module)
    pcw = df.welfare / df.n_members
    rho = pcw.rank().corr(_num(df.quintile).rank(), method="spearman")
    print(f"  [2000] hh {len(df):,}; size==taille "
          f"{(df.n_members - _num(df.taille)).abs().le(0).mean():.3f}; "
          f"Spearman(built pc welfare, official quintile) {rho:.3f}; "
          f"shares: food {df.food.sum()/df.welfare.sum():.2f} own "
          f"{df.own.sum()/df.welfare.sum():.2f} nonfood "
          f"{(df.nf1+df.nf2+df.nf3).sum()/df.welfare.sum():.2f}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"RWA 2000: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc cons "
          f"RWF{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def ingest(year):
    if year == 2000:
        return ingest_2000()
    pov_f, per_f = FILES[year]
    per = pd.read_stata(per_f, convert_categoricals=False,
                        columns=["hhid", "s1q3y"])
    a = _num(per.s1q3y).where(lambda x: x <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=per.hhid.astype("Int64").astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})

    p = pd.read_stata(pov_f, convert_categoricals=False,
                      columns=["hhid", "cons1", "member", "weight", "ur"])
    base = pd.DataFrame({
        "weight": _num(p.weight).to_numpy(),
        "welfare": _num(p.cons1).to_numpy(),
        "urban": (_num(p.ur) == 1).astype(int).to_numpy(),
        "hhsize": _num(p.member).to_numpy()},
        index=p.hhid.astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [{year}] matched {len(df)/len(p):.3f}; size==member "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"RWA {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc cons "
          f"RWF{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or [2000, *FILES]
    for year in only:
        out = ingest(year)
        out.to_parquet(CLEAN / f"hh_rwa_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
