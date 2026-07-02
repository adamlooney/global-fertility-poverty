"""01_ingest_egy.py — Egypt: ERF/OAMDI Harmonized HIECS (CAPMAS).

Loose .dta waves on hand: 1999, 2004, 2008, 2010, 2012 (V2) + 2021 (V3).
(2015/2017/2019 still inside .rar archives — extract and add to WAVES.)

HH file: caseser (hh id, unique), hweight (hh weight), rururb (==1 is URBAN,
verified by higher per-capita expenditure every wave), totexp (total household
expenditure = welfare aggregate). IND file: caseser + page (age, 0-105, no NA)
-> roster counts; n_members reproduces HH `hnum` exactly.

CAVEAT (reported, not a bug): at $3.00/day (2021 PPP) Egypt has near-zero
poverty every wave (PIP H: 1999 0.0%, 2004 4.1%, 2012 1.3%, 2021 1.4%), so the
family-size SHARE is only meaningful at the higher $4.20/$8.30 lines. Welfare is
stored as total expenditure; the line is applied downstream after PIP anchoring.

Output: data/clean/hh_egy_{year}.parquet (base-7 schema + n_kids_0_14).
"""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"C:/Users/adaml/Downloads")
OUT = ROOT / "data" / "clean"
OUT.mkdir(parents=True, exist_ok=True)

WAVES = {1999: "99", 2004: "04", 2008: "08", 2010: "10", 2012: "12",
         2015: "15", 2017: "17", 2019: "19", 2021: "21"}
VER = {y: ("V3" if y >= 2015 else "V2") for y in WAVES}
BASE7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]


def ingest(year):
    yy, ver = WAVES[year], VER[year]
    hh = pd.read_stata(SRC / f"Egypt{yy}-HH-{ver}.dta", convert_categoricals=False,
                       columns=["caseser", "hweight", "rururb", "totexp"])
    ind = pd.read_stata(SRC / f"Egypt{yy}-IND-{ver}.dta", convert_categoricals=False,
                        columns=["caseser", "page"])
    a = ind.page
    g = (ind.assign(_k=(a <= 17), _k14=(a <= 14))
         .groupby("caseser")
         .agg(n_members=("page", "size"), n_kids=("_k", "sum"),
              n_kids_0_14=("_k14", "sum"))
         .reset_index())
    # adults = everyone not a known child (18+ OR the rare missing age, e.g. 2
    # persons in 1 hh in 2017), so the base-7 invariant n_members==n_kids+n_adults
    # holds exactly (the transport counterfactual denominator is n_adults+n_kids_cf).
    g["n_adults"] = g.n_members - g.n_kids
    df = hh.merge(g, on="caseser", how="inner", validate="1:1")
    df = df.rename(columns={"caseser": "hhid", "hweight": "weight", "totexp": "welfare"})
    df["urban"] = (df.rururb == 1).astype(int)
    df = df[BASE7 + ["n_kids_0_14"]].dropna(subset=BASE7)
    df = df[df.welfare > 0].reset_index(drop=True)
    df.to_parquet(OUT / f"hh_egy_{year}.parquet")
    w = df.weight
    print(f"{year}: {len(df):>6,} hh | kids/hh(0-17)={ (w*df.n_kids).sum()/w.sum():.2f} "
          f"| kids/hh(0-14)={ (w*df.n_kids_0_14).sum()/w.sum():.2f} "
          f"| urban={ (w*df.urban).sum()/w.sum():.2f} "
          f"| n_members==n_kids+n_adults: {bool((df.n_members==df.n_kids+df.n_adults).all())}")


if __name__ == "__main__":
    for y in WAVES:
        ingest(y)
    print("done -> data/clean/hh_egy_*.parquet")
