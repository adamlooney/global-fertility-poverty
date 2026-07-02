"""01_ingest_ehcvm.py — WAEMU EHCVM 2018 + 2021 -> harmonized household tables.

One standardized ingest for five countries: BFA, CIV, MLI, NER, SEN
(World Bank / WAEMU harmonized survey; PIP's source for all five, and PIP
has anchor rows at 2018 and 2021 for each).

Files per (country, wave):
  ehcvm_welfare_*{ccc}{yyyy}.dta  hhid, hhweight, hhsize, milieu (1=urban
                                  2=rural), pcexp = official per-capita
                                  welfare (spatially/temporally deflated)
  ehcvm_individu_*{ccc}{yyyy}.dta hhid, age, resid (1 = resident member)

Welfare = pcexp x hhsize (official aggregate). Kids = resident roster
members aged 0-17. BFA 2021 files carry a "_2b_" infix — matched by glob.

Output: data/clean/hh_{ccc}_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

COUNTRIES = ["bfa", "civ", "mli", "ner", "sen"]
YEARS = [2018, 2021]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _find(iso, year, stem):
    d = RAW / iso / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_{stem}_*{iso}{year}.dta")) or \
        sorted(d.glob(f"ehcvm_{stem}_{iso}{year}.dta"))
    if not hits:
        raise FileNotFoundError(f"{iso} {year}: no ehcvm_{stem} file in {d}")
    return hits[0]


def ingest(iso, year):
    w = pd.read_stata(_find(iso, year, "welfare"), convert_categoricals=False)
    ind = pd.read_stata(_find(iso, year, "individu"), convert_categoricals=False,
                        columns=["hhid", "age", "resid"])
    ind = ind[_num(ind.resid).fillna(1) == 1]
    age = _num(ind.age).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_one": 1, "_k": (age <= 17).astype(int).to_numpy()},
                     index=ind.hhid.astype(str).str.strip()).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._one.size(), "n_kids": g._k.sum()})

    base = pd.DataFrame({
        "weight": _num(w.hhweight).to_numpy(),
        "welfare": (_num(w.pcexp) * _num(w.hhsize)).to_numpy(),
        "urban": (_num(w.milieu) == 1).astype(int).to_numpy(),
        "hhsize": _num(w.hhsize).to_numpy()},
        index=w.hhid.astype(str).str.strip())
    df = kids.join(base, how="inner")
    match = len(df) / len(w)
    szchk = (df.n_members - df.hhsize).abs().le(1).mean()
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"{iso.upper()} {year}: {len(out):,} hh (matched {match:.3f}, size"
          f"±1 {szchk:.3f}) | pop {pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc exp "
          f"{np.average(out.welfare/out.n_members, weights=pw):,.0f} FCFA/yr")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = sys.argv[1:] or COUNTRIES
    for iso in only:
        for year in YEARS:
            try:
                out = ingest(iso, year)
                out.to_parquet(CLEAN / f"hh_{iso}_{year}.parquet", index=False)
            except Exception as e:  # noqa: BLE001
                print(f"{iso} {year} FAILED: {e}", file=sys.stderr)
                raise


if __name__ == "__main__":
    main()
