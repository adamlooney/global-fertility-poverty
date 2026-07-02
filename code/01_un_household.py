"""01_un_household.py — Parse UN DESA Database on Household Size and Composition 2022.

Extracts, for each country-year-source observation:
  avg_hh_size, share by size bucket, avg members under 15 (children proxy),
  avg members 20-64 (adults proxy), avg under-20 counts.

Output: data/clean/un_household_size.csv  (all countries, all sources)
Also prints coverage for the 20 prototype countries.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "undesa" / "undesa_pd_2022_hh-size-composition.xlsx"
OUT = ROOT / "data" / "clean" / "un_household_size.csv"

COUNTRIES = {
    "IND": 356, "CHN": 156, "IDN": 360, "BGD": 50, "PAK": 586, "NGA": 566,
    "ETH": 231, "BRA": 76, "MEX": 484, "VNM": 704, "PHL": 608, "EGY": 818,
    "COD": 180, "TZA": 834, "KEN": 404, "UGA": 800, "MMR": 104, "PER": 604,
    "COL": 170, "ZAF": 710,
}
ISO_NUM_TO_A3 = {v: k for k, v in COUNTRIES.items()}

COLS = {
    0: "country", 1: "iso_num", 2: "source", 3: "ref_date",
    4: "avg_hh_size",
    5: "sh_size_1", 6: "sh_size_2_3", 7: "sh_size_4_5", 8: "sh_size_6p",
    25: "avg_u15_all_hh",
    27: "avg_u20_all_hh",
    29: "avg_20_64_all_hh",
}


def parse_date(v):
    """Reference dates are a mix of datetimes and dd/mm/yyyy strings."""
    if pd.isna(v):
        return pd.NaT
    if isinstance(v, pd.Timestamp):
        return v
    try:
        return pd.to_datetime(str(v), dayfirst=True, errors="coerce")
    except Exception:  # noqa: BLE001
        return pd.NaT


def main() -> None:
    raw = pd.read_excel(RAW, sheet_name="HH size and composition 2022",
                        header=None, skiprows=5)
    df = raw[list(COLS)].rename(columns=COLS)
    df = df.dropna(subset=["country", "iso_num"])
    df["iso_num"] = pd.to_numeric(df["iso_num"], errors="coerce")
    df = df.dropna(subset=["iso_num"])
    df["iso_num"] = df["iso_num"].astype(int)
    df["date"] = df["ref_date"].map(parse_date)
    df["year"] = df["date"].dt.year
    for c in ["avg_hh_size", "sh_size_1", "sh_size_2_3", "sh_size_4_5",
              "sh_size_6p", "avg_u15_all_hh", "avg_u20_all_hh",
              "avg_20_64_all_hh"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["iso3"] = df["iso_num"].map(ISO_NUM_TO_A3)
    df = df.drop(columns=["ref_date", "date"]).sort_values(["iso_num", "year"])
    df.to_csv(OUT, index=False)
    print(f"{len(df)} rows -> {OUT.relative_to(ROOT)}")

    # coverage for prototype countries
    print("\n=== PROTOTYPE COVERAGE (years with avg_u15 non-missing) ===")
    sub = df[df.iso3.notna() & df.avg_u15_all_hh.notna()]
    for iso, g in sub.groupby("iso3"):
        yrs = sorted(g.year.dropna().astype(int).unique())
        early = [y for y in yrs if y <= 1995]
        late = [y for y in yrs if y >= 2014]
        print(f"{iso}: {len(yrs)} obs, range {min(yrs)}-{max(yrs)}, "
              f"<=1995: {early}, >=2014: {late}")
    missing = sorted(set(COUNTRIES) - set(sub.iso3.unique()))
    print("missing entirely:", missing or "none")


if __name__ == "__main__":
    main()
