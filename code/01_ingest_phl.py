"""01_ingest_phl.py — Philippines FIES -> harmonized household tables.

Eight waves: 1985, 1988, 1991, 1994, 1997, 2000, 2009 (+2003 SKIPPED —
its PUF has no urban/rural variable, only REGN + asset dummies; not a
chaining node, so dropped rather than run single-cell).

FIES is household-level only (no person roster, ever). All ingested waves
carry exclusive age-band member counts (verified: bands sum to total):
  <1, 1-6, 7-14, 15-24, 25+  ->  KIDS MARGIN = MEMBERS UNDER 15
(not 0-17 — flag in pooled tables; transport mechanics identical).
PUFs after 2009 (2015/2018/2021/2023) carry NO age info at all (FSIZE
only) — the micro chain ends at 2009; later years go to the model layer.

Welfare = TOTEX (total family expenditure; PIP concept = consumption).
Weights: RFADJ has ONE IMPLIED DECIMAL in 1985/1988/1991 (divide by 10 —
raw sums give impossible household counts); from 1994 the published
weights are level (RFADJ 1994, RFACT 1997+, sums ~13-19M households).
Urban: URB==1 (1985-94), URBANITY==1 (1997/2000), W_URB2==1 (2009).
2000 quirk: Vol.2 data file is named 'FIES PUF 2002 Vol.2.csv' (PSA
misnaming inside the 2000 PUF).

Output: data/clean/hh_phl_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "phl"
CLEAN = ROOT / "data" / "clean"

B_OLD = ["Z2111_LESS1", "Z2121_LESS7", "Z2131_LESS15",
         "Z2141_LESS25", "Z2151_25OVER"]
B_NEW = ["Z2111_M_LESS_1", "Z2121_M_LESS_7", "Z2131_M_LESS_15",
         "Z2141_M_LESS_25", "Z2151_M_25_OVER"]

WAVES = {
    1985: {"file": "fies1985/FIES PUF 1985.CSV", "weight": "RFADJ",
           "wscale": 10.0, "urban": "URB", "tot": "Z2101_THMEM",
           "bands": B_OLD},
    1988: {"file": "fies1988/FIES PUF 1988.CSV", "weight": "RFADJ",
           "wscale": 10.0, "urban": "URB", "tot": "Z2101_THMEM",
           "bands": B_OLD},
    1991: {"file": "fies1991/FIES PUF 1991.CSV", "weight": "RFADJ",
           "wscale": 10.0, "urban": "URB", "tot": "Z2101_THMEM",
           "bands": B_OLD},
    1994: {"file": "fies1994/FIES PUF 1994.CSV", "weight": "RFADJ",
           "wscale": 1.0, "urban": "URB", "tot": "Z2101_THMEM",
           "bands": B_OLD},
    1997: {"file": "fies1997/FIES PUF 1997 Vol.2.CSV", "weight": "RFACT",
           "wscale": 1.0, "urban": "URBANITY", "tot": "Z2101_TOT_MEM",
           "bands": B_NEW},
    2000: {"file": "fies2000/Volume 2/FIES PUF 2002 Vol.2.csv",
           "weight": "RFACT", "wscale": 1.0, "urban": "URBANITY",
           "tot": "Z2101_TOT_MEM", "bands": B_NEW},
    2009: {"file": "fies2009/Volume 2/FIES PUF 2009 Vol.2.CSV",
           "weight": "RFACT", "wscale": 1.0, "urban": "W_URB2",
           "tot": "Z2101_TOT_MEM", "bands": B_NEW[:4]},  # no 25+ col
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def ingest(year):
    cfg = WAVES[year]
    df = pd.read_csv(RAW / cfg["file"], low_memory=False)
    df.columns = [c.upper().strip() for c in df.columns]
    bands = [b for b in cfg["bands"] if b in df.columns]
    n_members = _num(df[cfg["tot"]])
    band_sum = sum(_num(df[b]).fillna(0) for b in bands)
    full = len(bands) == 5
    chk = (band_sum == n_members).mean() if full else \
        (band_sum <= n_members).mean()
    print(f"  [{year}] bands {'==' if full else '<='} total: {chk:.3f}")
    under15 = sum(_num(df[b]).fillna(0) for b in bands[:3])
    out = pd.DataFrame({
        "hhid": df.index.astype(str),
        "weight": _num(df[cfg["weight"]]) / cfg["wscale"],
        "n_kids": under15,
        "n_members": n_members,
        "welfare": _num(df["TOTEX"]),
        "urban": (_num(df[cfg["urban"]]) == 1).astype(int),
    })
    out["n_kids"] = out[["n_kids", "n_members"]].min(axis=1)
    out["n_adults"] = (out.n_members - out.n_kids).clip(lower=0)
    out = out[["hhid", "weight", "n_kids", "n_adults", "n_members",
               "welfare", "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"PHL {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.0f}M | kids(<15)/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc exp "
          f"P{np.average(out.welfare/out.n_members, weights=pw):,.0f}/yr")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(WAVES)
    for year in only:
        try:
            out = ingest(year)
            out.to_parquet(CLEAN / f"hh_phl_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"PHL {year} FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
