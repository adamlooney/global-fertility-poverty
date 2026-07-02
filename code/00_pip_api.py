"""00_pip_api.py — Pull World Bank PIP data for the Phase 0 prototype.

Pulls, for the 20 prototype countries (>=80% of the 1990 global poor):
  1. Survey-year series at the $3.00 (2021 PPP) line: headcount, mean, deciles, gini, pop.
  2. Interpolated (fill_gaps) reference-year estimates for 1990 and 2019 at all four lines
     ($2.15, $3.00, $4.20, $8.30).
  3. Global + regional aggregates (pip-grp) at $3.00 for the 1990-2019 decline context.

Everything cached to data/raw/pip/. Re-run safe (skips existing cache unless --refresh).

Usage:  python code/00_pip_api.py [--refresh]
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "pip"
CLEAN = ROOT / "data" / "clean"
RAW.mkdir(parents=True, exist_ok=True)
CLEAN.mkdir(parents=True, exist_ok=True)

BASE = "https://api.worldbank.org/pip/v1"

# 20 prototype countries (PLAN.md Phase 0), ISO3
COUNTRIES = [
    "IND", "CHN", "IDN", "BGD", "PAK", "NGA", "ETH", "BRA", "MEX", "VNM",
    "PHL", "EGY", "COD", "TZA", "KEN", "UGA", "MMR", "PER", "COL", "ZAF",
]

LINES = [2.15, 3.00, 4.20, 8.30]
REF_YEARS = [1990, 2019]
MAIN_LINE = 3.00


def fetch(url: str, cache_name: str, refresh: bool = False) -> list:
    """Fetch URL -> JSON list, with file cache."""
    cache = RAW / cache_name
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    req = urllib.request.Request(url, headers={"User-Agent": "global-fertility-poverty/0.1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode())
            cache.write_text(json.dumps(data))
            return data
        except Exception as e:  # noqa: BLE001 — retry then surface
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} after error: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    refresh = "--refresh" in sys.argv
    cstr = ",".join(COUNTRIES)

    # 1. survey-year series at main line
    print("Pulling survey-year series at $%.2f ..." % MAIN_LINE)
    rows = fetch(
        f"{BASE}/pip?country={cstr}&year=all&povline={MAIN_LINE}&format=json",
        "survey_series_300.json", refresh,
    )
    surveys = pd.DataFrame(rows)
    surveys.to_csv(CLEAN / "pip_survey_series.csv", index=False)
    print(f"  {len(surveys)} country-year survey rows -> data/clean/pip_survey_series.csv")

    # 2. fill_gaps reference-year estimates, all lines x {1990, 2019}
    ref_frames = []
    for line in LINES:
        for yr in REF_YEARS:
            print(f"Pulling fill_gaps {yr} at ${line:.2f} ...")
            rows = fetch(
                f"{BASE}/pip?country={cstr}&year={yr}&povline={line}"
                f"&fill_gaps=true&format=json",
                f"refyear_{yr}_{int(line * 100)}.json", refresh,
            )
            ref_frames.append(pd.DataFrame(rows))
    ref = pd.concat(ref_frames, ignore_index=True)
    ref.to_csv(CLEAN / "pip_refyear_estimates.csv", index=False)
    print(f"  {len(ref)} rows -> data/clean/pip_refyear_estimates.csv")

    # 3. global/regional aggregates at main line, all years
    print("Pulling global/regional aggregates ...")
    rows = fetch(
        f"{BASE}/pip-grp?country=all&year=all&povline={MAIN_LINE}&group_by=wb&format=json",
        "global_agg_300.json", refresh,
    )
    agg = pd.DataFrame(rows)
    agg.to_csv(CLEAN / "pip_global_agg.csv", index=False)
    print(f"  {len(agg)} rows -> data/clean/pip_global_agg.csv")

    # validation block
    print("\n=== VALIDATION ===")
    nat = ref[(ref.reporting_level == "national")]
    for yr in REF_YEARS:
        sub = nat[(nat.reporting_year == yr) & (nat.poverty_line == MAIN_LINE)]
        got = sorted(sub.country_code.unique())
        missing = sorted(set(COUNTRIES) - set(got))
        npoor = (sub.headcount * sub.reporting_pop).sum() / 1e6
        print(f"{yr}: {len(got)}/20 countries at ${MAIN_LINE:.2f}; "
              f"poor in covered countries = {npoor:,.0f}M; missing: {missing or 'none'}")
    g = agg[agg.region_code == "WLD"].sort_values("reporting_year")
    for yr in REF_YEARS:
        r = g[g.reporting_year == yr]
        if len(r):
            print(f"WORLD {yr}: headcount {r.headcount.iloc[0]:.3f}, "
                  f"poor {r.pop_in_poverty.iloc[0] / 1e6:,.0f}M")


if __name__ == "__main__":
    main()
