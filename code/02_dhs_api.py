"""02_dhs_api.py — Pull DHS API indicators for the Phase 0 copula calibration.

Pulls TFR by wealth quintile (FE_FRTR_W_TFR, breakdown=all) plus mean household
size (HC_HHSZ_H_MNS) for every prototype country with DHS surveys. The
wealth-quintile TFR gradient pins the sign/steepness of the size-consumption
rank correlation used in the prototype copula.

Output: data/clean/dhs_tfr_wealth.csv, data/clean/dhs_hh_size.csv
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "dhs_api"
CLEAN = ROOT / "data" / "clean"
RAW.mkdir(parents=True, exist_ok=True)

BASE = "https://api.dhsprogram.com/rest/dhs"

# DHS country codes for the prototype set (China has no DHS; Mexico 1987 only)
DHS_CODES = {
    "IND": "IA", "IDN": "ID", "BGD": "BD", "PAK": "PK", "NGA": "NG",
    "ETH": "ET", "BRA": "BR", "MEX": "MX", "VNM": "VN", "PHL": "PH",
    "EGY": "EG", "COD": "CD", "TZA": "TZ", "KEN": "KE", "UGA": "UG",
    "MMR": "MM", "PER": "PE", "COL": "CO", "ZAF": "ZA",
}
A2_TO_A3 = {v: k for k, v in DHS_CODES.items()}


def fetch_all(indicator: str, cache_name: str) -> pd.DataFrame:
    """Fetch an indicator for all prototype countries, paged, cached."""
    cache = RAW / cache_name
    if cache.exists():
        return pd.DataFrame(json.loads(cache.read_text()))
    rows, page = [], 1
    cstr = ",".join(DHS_CODES.values())
    while True:
        url = (f"{BASE}/data?indicatorIds={indicator}&countryIds={cstr}"
               f"&breakdown=all&f=json&perPage=1000&page={page}")
        req = urllib.request.Request(url, headers={"User-Agent": "gfp/0.1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read().decode())
        rows.extend(d.get("Data", []))
        if page >= d.get("TotalPages", 1):
            break
        page += 1
        time.sleep(0.5)
    cache.write_text(json.dumps(rows))
    return pd.DataFrame(rows)


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    keep = ["DHS_CountryCode", "CountryName", "SurveyYear", "SurveyId",
            "CharacteristicCategory", "CharacteristicLabel", "Value"]
    out = df[keep].copy()
    out["iso3"] = out.DHS_CountryCode.map(A2_TO_A3)
    return out


def main() -> None:
    print("Pulling TFR (FE_FRTR_W_TFR) ...")
    tfr = tidy(fetch_all("FE_FRTR_W_TFR", "tfr_all.json"))
    sub = tfr[tfr.CharacteristicCategory.isin(["Total", "Wealth quintile"])]
    sub.to_csv(CLEAN / "dhs_tfr_wealth.csv", index=False)
    print(f"  {len(sub)} rows -> data/clean/dhs_tfr_wealth.csv")

    print("Pulling mean household size (HC_HHSZ_H_MNS) ...")
    try:
        hh = tidy(fetch_all("HC_HHSZ_H_MNS", "hhsize_all.json"))
        hh.to_csv(CLEAN / "dhs_hh_size.csv", index=False)
        print(f"  {len(hh)} rows -> data/clean/dhs_hh_size.csv")
    except Exception as e:  # noqa: BLE001
        print(f"  household size indicator failed ({e}); TFR alone suffices "
              "for the prototype gradient", file=sys.stderr)

    # validation: quintile gradient per country, latest survey
    print("\n=== TFR WEALTH GRADIENT (latest survey per country) ===")
    wq = sub[sub.CharacteristicCategory == "Wealth quintile"].copy()
    wq["SurveyYear"] = wq.SurveyYear.astype(int)
    for iso, g in wq.groupby("iso3"):
        last = g[g.SurveyYear == g.SurveyYear.max()]
        piv = last.set_index("CharacteristicLabel").Value
        lo = piv.get("Lowest"); hi = piv.get("Highest")
        if lo is not None and hi is not None:
            print(f"{iso} ({last.SurveyYear.iloc[0]}): "
                  f"TFR lowest-quintile {lo:.1f} vs highest {hi:.1f} "
                  f"(ratio {lo / hi:.2f})")
    print("\nNo DHS at all:", sorted(set(DHS_CODES) - set(tfr.iso3.dropna().unique())),
          "+ CHN (never had DHS)")


if __name__ == "__main__":
    main()
