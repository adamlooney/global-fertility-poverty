"""01_ingest_chn.py — China CHIP -> harmonized household tables.

Waves: CHIP 1988 (ICPSR 9836), 1995 (ICPSR 3012), 2002 (ICPSR 21741).
Rural and urban are SEPARATE samples with no weights; the runner anchors
each to PIP's own rural/urban headcount and weights cells to PIP's
reporting_pop (rural/urban populations). Migrant samples (2002 DS0009/10)
are excluded — PIP's CRHS/CUHS frame excluded migrants too.

Welfare concepts (match PIP's): 1988 = INCOME (PIP China is income-based
until 1990; anchor to PIP 1987); 1995/2002 = CONSUMPTION (anchor to PIP
1996/2002).
  1988 rural:  HNET88 (net household income; survey aggregate).
  1988 urban:  no usable total (V216/V218 are 99% missing-sentinel) —
               assembled from per-member MONTHLY components x 12
               (V201-V207, V209, V213, V214, V221; top-level codes only,
               lettered subitems excluded) + household-level annual items
               (TIK + V301-V312). Validation: pc mean 1,452 vs
               Khan-Riskin 1,402.
  1995 rural:  B700 (total hh expenditure, incl. in-kind) minus B7130
               (fixed capital for production) and B7140 (taxes & fees).
  1995 urban:  H53 (total consumption expenditures, questionnaire q520).
  2002 rural:  H1_600 (total consumption expenditure, incl. in-kind).
  2002 urban:  E (consumptive expenditure).

All-9s missing sentinels (999...9 and 99999.9) cleaned everywhere; ages
>120 treated as missing. Kids = roster members aged 0-17.

Output: data/clean/hh_chn_{year}.parquet (urban flag distinguishes the
two samples; weight = 1.0 placeholder, set by the runner).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chn"
CLEAN = ROOT / "data" / "clean"

_SENTINELS = [999999, 9999999, 99999999, 999999999, 99999.9, 99999]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _clean(s):
    """All-9s missing codes -> NaN (99999.9 float code in CHIP 1988 urban)."""
    s = _num(s)
    return s.where(~s.isin(_SENTINELS), np.nan)


def _kids_table(ind, key_cols, age_col):
    """Household table of member counts and kids (age 0-17) from a roster."""
    age = _num(ind[age_col]).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_age": age, "_k": (age <= 17).astype(int)}) \
        .groupby([ind[c] for c in key_cols])
    return pd.DataFrame({"n_members": g._age.size(), "n_kids": g._k.sum()})


def _assemble(hh_kids, welfare, year, urban):
    df = hh_kids.join(welfare.rename("welfare"), how="inner").reset_index(drop=True)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["urban"] = urban
    df["weight"] = 1.0   # placeholder; runner sets cell population weights
    df["hhid"] = f"{year}_{'u' if urban else 'r'}_" + df.index.astype(str)
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.n_members > 0) & (out.welfare >= 0)]
    lab = "urban" if urban else "rural"
    print(f"CHN {year} {lab}: {len(out):,} households | kids/hh "
          f"{out.n_kids.mean():.2f} | hh size {out.n_members.mean():.2f} | "
          f"pc welfare {(out.welfare/out.n_members).mean():,.0f} yuan/yr")
    return out


def ingest_1988() -> pd.DataFrame:
    d = RAW / "chip1988" / "ICPSR_09836"
    # rural: HNET88 in the household file (99999999 = missing, 270 hh)
    ri = pd.read_stata(d / "DS0001" / "09836-0001-Data.dta",
                       convert_categoricals=False, columns=["UCODE", "AGE"])
    rh = pd.read_stata(d / "DS0002" / "09836-0002-Data.dta",
                       convert_categoricals=False, columns=["UCODE", "HNET88"])
    rk = _kids_table(ri, ["UCODE"], "AGE")
    rw = _clean(rh.HNET88).groupby(rh.UCODE).first()
    rural = _assemble(rk, rw, 1988, urban=0)

    # urban: per-member MONTHLY income components x 12 + hh-level annual items
    monthly = ["V201", "V202", "V203", "V204", "V205", "V206", "V207",
               "V209", "V213", "V214", "V221"]
    ui = pd.read_stata(d / "DS0003" / "09836-0003-Data.dta",
                       convert_categoricals=False,
                       columns=["UCODE", "V105"] + monthly)
    mo = sum(_clean(ui[c]).fillna(0) for c in monthly)
    ind_inc = (12.0 * mo).groupby(ui.UCODE).sum()
    uh = pd.read_stata(d / "DS0004" / "09836-0004-Data.dta",
                       convert_categoricals=False)
    hhlev = ["TIK"] + [f"V3{i:02d}" for i in range(1, 13)]
    extra = sum(_clean(uh[c]).fillna(0) for c in hhlev)
    uw = (extra.set_axis(uh.UCODE) +
          ind_inc.reindex(uh.UCODE).fillna(0).values).groupby(level=0).first()
    uk = _kids_table(ui, ["UCODE"], "V105")
    urban = _assemble(uk, uw, 1988, urban=1)
    return pd.concat([rural, urban], ignore_index=True)


def ingest_1995() -> pd.DataFrame:
    d = RAW / "chip1995" / "ICPSR_03012"
    # rural: key = A1 (prov+county) + B101 (hh number); B105 = age (q105);
    # welfare = B700 total expenditure - B7130 fixed capital - B7140 taxes
    ri = pd.read_stata(d / "DS0001" / "03012-0001-Data.dta",
                       convert_categoricals=False,
                       columns=["A1", "B101", "B105"])
    rh = pd.read_stata(d / "DS0002" / "03012-0002-Data.dta",
                       convert_categoricals=False,
                       columns=["A1", "B101", "B700", "B7130", "B7140"])
    rk = _kids_table(ri, ["A1", "B101"], "B105")
    rw = (_clean(rh.B700).fillna(0) - _clean(rh.B7130).fillna(0)
          - _clean(rh.B7140).fillna(0)).clip(lower=0)
    rw = rw.groupby([rh.A1, rh.B101]).first()
    rural = _assemble(rk, rw, 1995, urban=0)

    # urban: N1 key; A5 = age (q5); H53 = total consumption expenditures (q520)
    ui = pd.read_stata(d / "DS0003" / "03012-0003-Data.dta",
                       convert_categoricals=False, columns=["N1", "A5"])
    uh = pd.read_stata(d / "DS0004" / "03012-0004-Data.dta",
                       convert_categoricals=False, columns=["N1", "H53"])
    uk = _kids_table(ui, ["N1"], "A5")
    uw = _clean(uh.H53).groupby(uh.N1).first()
    urban = _assemble(uk, uw, 1995, urban=1)
    return pd.concat([rural, urban], ignore_index=True)


def ingest_2002() -> pd.DataFrame:
    d = RAW / "chip2002" / "ICPSR_21741"
    # rural: COUN/VILL/HOUS key; P1_5 = age; H1_600 = total consumption exp.
    ri = pd.read_stata(d / "DS0006" / "21741-0006-Data.dta",
                       convert_categoricals=False,
                       columns=["COUN", "VILL", "HOUS", "P1_5"])
    rh = pd.read_stata(d / "DS0007" / "21741-0007-Data.dta",
                       convert_categoricals=False,
                       columns=["COUN", "VILL", "HOUS", "H1_600"])
    rk = _kids_table(ri, ["COUN", "VILL", "HOUS"], "P1_5")
    rw = _clean(rh.H1_600).groupby([rh.COUN, rh.VILL, rh.HOUS]).first()
    rural = _assemble(rk, rw, 2002, urban=0)

    # urban: PCODE unique across cities; P106 = age; E = consumptive expenditure
    ui = pd.read_stata(d / "DS0001" / "21741-0001-Data.dta",
                       convert_categoricals=False, columns=["PCODE", "P106"])
    uh = pd.read_stata(d / "DS0004" / "21741-0004-Data.dta",
                       convert_categoricals=False, columns=["PCODE", "E"])
    uk = _kids_table(ui, ["PCODE"], "P106")
    uw = _clean(uh.E).groupby(uh.PCODE).first()
    urban = _assemble(uk, uw, 2002, urban=1)
    return pd.concat([rural, urban], ignore_index=True)


INGEST = {1988: ingest_1988, 1995: ingest_1995, 2002: ingest_2002}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        try:
            out = INGEST[year]()
            out.to_parquet(CLEAN / f"hh_chn_{year}.parquet", index=False)
            print(f"  -> hh_chn_{year}.parquet ({len(out):,} households)")
        except Exception as e:  # noqa: BLE001
            print(f"CHN {year} FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
