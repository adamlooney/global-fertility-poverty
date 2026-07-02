"""01_ingest_zaf.py — South Africa PSLSD 1993 + IES 2010-11 -> harmonized tables.

PIP anchors 1993c (PSLSD = PIP's source) and 2010c (IES). LCS 2014-15 on disk
is the COICOP-item "total" file ONLY — no person file, no ages -> deferred
until the LCS persons file is downloaded (manual-steps §10).

  1993 PSLSD: welfare = totmexp (total monthly expenditure, hhexptl.dta);
        weight = rcweight (census-raised) + urban from strata2.dta
        (household-level; metro 1=metro 2=urban 3=rural -> urban = {1,2});
        roster = m8_hrost.dta filtered to mcode==1 (members — reproduces
        hhsizem exactly; mcode==2 are non-resident listed persons).
        weight02.dta is a province x race summary table, NOT hh weights.
        FLAG: weighted pop 39.9M vs WPP 43.3M (-7.9%) — weights raised to
        pre-revision 1991-census projections; WPP later revised 1990s SA
        upward. Headcount is PIP-anchored and aggregation uses PIP pops,
        so this is a documented vintage gap, not a pipeline error
        (rsweight is worse at 37.9M; rcweight is the census-raised one).
  2010 IES: House_info_v1 is one-stop (UQNO, Consumptions = constructed
        annual consumption aggregate, Hsize, Full_calwgt, Settlement_type
        1=urban formal 2=urban informal 3=traditional 4=rural formal ->
        urban = {1,2}); roster = Person_info_v1 (Q14AGE).

Output: data/clean/hh_zaf_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zaf"
CLEAN = ROOT / "data" / "clean"


def _finalize(df, year, cur):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"ZAF {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc welfare "
          f"{cur}{np.average(out.welfare/out.n_members, weights=pw):,.0f}")
    return out


def ingest_1993():
    base = RAW / "pslsd1993"
    r = pd.read_stata(base / "Stata" / "Group A" / "pslsd 1993 m8_hrost.dta",
                      convert_categoricals=False,
                      columns=["hhid", "mcode", "age"])
    r = r[r.mcode == 1]  # members only — reproduces hhsizem exactly
    g = pd.DataFrame({"_o": 1,
                      "_k": (pd.to_numeric(r.age, errors="coerce") <= 17)
                      .astype(int).to_numpy()},
                     index=r.hhid.astype(int)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})

    e = pd.read_stata(base / "Stata" / "Group D" / "pslsd 1993 hhexptl.dta",
                      convert_categoricals=False, columns=["hhid", "totmexp"])
    s = pd.read_stata(base / "Stata" / "Group C" / "pslsd 1993 strata2.dta",
                      convert_categoricals=False,
                      columns=["hhid", "rcweight", "metro"])
    hh = e.merge(s, on="hhid", how="inner", validate="1:1")
    base_df = pd.DataFrame({
        "welfare": pd.to_numeric(hh.totmexp, errors="coerce").to_numpy(),
        "weight": pd.to_numeric(hh.rcweight, errors="coerce").to_numpy(),
        "urban": pd.to_numeric(hh.metro, errors="coerce").isin([1, 2])
        .astype(int).to_numpy()},
        index=hh.hhid.astype(int))
    df = kids.join(base_df, how="inner")
    print(f"  [1993] matched {len(df):,} of {len(kids):,} roster hh / "
          f"{len(hh):,} expenditure hh")
    return _finalize(df, 1993, "R")


def ingest_2010():
    h = pd.read_stata(RAW / "ies2010" / "Stata12" /
                      "IES 2010-2011 House_info_v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "Consumptions", "Hsize", "Full_calwgt",
                               "Settlement_type"])
    p = pd.read_stata(RAW / "ies2010" / "Stata12" /
                      "IES 2010-2011 Person_info_v1.dta",
                      convert_categoricals=False, columns=["UQNO", "Q14AGE"])
    a = pd.to_numeric(p.Q14AGE, errors="coerce").where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=p.UQNO.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})

    base_df = pd.DataFrame({
        "welfare": pd.to_numeric(h.Consumptions, errors="coerce").to_numpy(),
        "weight": pd.to_numeric(h.Full_calwgt, errors="coerce").to_numpy(),
        "urban": pd.to_numeric(h.Settlement_type, errors="coerce")
        .isin([1, 2]).astype(int).to_numpy(),
        "hsize": pd.to_numeric(h.Hsize, errors="coerce").to_numpy()},
        index=h.UQNO.astype(str))
    df = kids.join(base_df, how="inner")
    print(f"  [2010] matched {len(df)/len(h):.3f}; roster==Hsize "
          f"{(df.n_members - df.hsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2010, "R")


def ingest_2014():
    """LCS 2014-15 (DataFirst): households file one-stop (expenditure +
    expenditure_inkind, hhsize, hholds_wgt, SETTLEMENT_TYPE 1=urban formal
    2=urban informal 4=traditional 5=rural formal) + persons (Q14AGE)."""
    h = pd.read_stata(RAW / "lcs2014" / "stata" /
                      "lcs-2014-2015-households-v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "expenditure", "expenditure_inkind",
                               "hhsize", "hholds_wgt", "SETTLEMENT_TYPE"])
    p = pd.read_stata(RAW / "lcs2014" / "stata" /
                      "lcs-2014-2015-persons-final-v1.dta",
                      convert_categoricals=False, columns=["UQNO", "Q14AGE"])
    a = pd.to_numeric(p.Q14AGE, errors="coerce").where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=p.UQNO.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    base_df = pd.DataFrame({
        "welfare": (pd.to_numeric(h.expenditure, errors="coerce").fillna(0)
                    + pd.to_numeric(h.expenditure_inkind, errors="coerce")
                    .fillna(0)).to_numpy(),
        "weight": pd.to_numeric(h.hholds_wgt, errors="coerce").to_numpy(),
        "urban": pd.to_numeric(h.SETTLEMENT_TYPE, errors="coerce")
        .isin([1, 2]).astype(int).to_numpy(),
        "hsize": pd.to_numeric(h.hhsize, errors="coerce").to_numpy()},
        index=h.UQNO.astype(str))
    df = kids.join(base_df, how="inner")
    print(f"  [2014] matched {len(df)/len(h):.3f}; roster==hhsize "
          f"{(df.n_members - df.hsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2014, "R")


def ingest_2022():
    """IES 2022-23 (DataFirst v1.2): households file has EXPENDITURE (+
    in-kind), HSIZE, HHOLD_WGT; SETTLEMENT_TYPE lives in the separate
    geography file (1=urban 63.5%, 2=traditional, 3=farms); person AGE."""
    h = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-households-v1.2.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "EXPENDITURE", "EXPENDITURE_INKIND",
                               "HSIZE", "HHOLD_WGT"])
    geo = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-geography-v1.2.dta",
                        convert_categoricals=False,
                        columns=["UQNO", "SETTLEMENT_TYPE"])
    h = h.merge(geo, on="UQNO", how="left", validate="1:1")
    p = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-person-v1.2.dta",
                      convert_categoricals=False, columns=["UQNO", "AGE"])
    a = pd.to_numeric(p.AGE, errors="coerce").where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=p.UQNO.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    base_df = pd.DataFrame({
        "welfare": (pd.to_numeric(h.EXPENDITURE, errors="coerce").fillna(0)
                    + pd.to_numeric(h.EXPENDITURE_INKIND, errors="coerce")
                    .fillna(0)).to_numpy(),
        "weight": pd.to_numeric(h.HHOLD_WGT, errors="coerce").to_numpy(),
        "urban": (pd.to_numeric(h.SETTLEMENT_TYPE, errors="coerce") == 1)
        .astype(int).to_numpy(),
        "hsize": pd.to_numeric(h.HSIZE, errors="coerce").to_numpy()},
        index=h.UQNO.astype(str))
    df = kids.join(base_df, how="inner")
    print(f"  [2022] matched {len(df)/len(h):.3f}; roster==Hsize "
          f"{(df.n_members - df.hsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2022, "R")


INGEST = {1993: ingest_1993, 2010: ingest_2010, 2014: ingest_2014,
          2022: ingest_2022}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_zaf_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
