"""p5_ipums_extension_scan.py — how many (country, year) decomposition points does
IPUMS unlock, on top of the consumption-survey micro layer?

Idea #2 (Adam): with ONE consumption cross-section we have the real joint
distribution of (welfare, fertility) — its marginal welfare distribution AND the
consumption-fertility copula. IPUMS then supplies the fertility MARGINAL at other
census years (no consumption needed). The counterfactual "hold the consumption
distribution + copula fixed, swap fertility to the other year's census marginal"
is the same rank-preserving transport, anchored at the one consumption survey.

So a census year is an EXTENSION POINT for a country if it is >GAP years away from
every consumption year we have for that country. Two universes:
  A) our 23 micro countries (we already hold the consumption micro) — rock-solid;
  B) other countries with >=1 PIP consumption/income survey + IPUMS censuses —
     the potential reach (needs one consumption micro per country, or a borrowed
     regional gradient).

Idea #1 (describe fertility decline broadly, esp. pre-consumption-data): pure
IPUMS coverage — countries, samples, how far back, long spans.

Reads out/ipums_summary.csv (hh_grouping_ok==1), code/03_run_phase1.COUNTRIES,
data/external/pip/pip_300_surveyonly_2026-06-10.csv. Writes out/ipums_extension_scan.csv.
"""
import importlib.util as _ilu
import re
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)

ROOT = _here.parent
OUT = ROOT / "out"
PIP = ROOT / "data" / "external" / "pip" / "pip_300_surveyonly_2026-06-10.csv"
GAP = 2          # a census year >GAP yrs from every survey year is a new time point


def ipums_years():
    c = pd.read_csv(OUT / "ipums_summary.csv")
    c = c[c.hh_grouping_ok == 1]
    c = c[~c.iso3.astype(str).str.match(r"^C\d")]      # drop unmapped C#### codes
    return {iso: sorted(set(g.year.astype(int)))
            for iso, g in c.groupby("iso3")}


def pip_years():
    d = pd.read_csv(PIP)
    d = d[d.reporting_level == "national"]
    return {iso: sorted(set(g.reporting_year.round().astype(int)))
            for iso, g in d.groupby("country_code")}


def new_points(census, survey, gap=GAP):
    """census years that are >gap yrs from EVERY survey year (the genuinely new
    time points), split pre / interior / post relative to the survey span."""
    if not survey:
        return [], [], []
    lo, hi = min(survey), max(survey)
    add = [y for y in census if min(abs(y - s) for s in survey) > gap]
    pre = [y for y in add if y < lo]
    post = [y for y in add if y > hi]
    interior = [y for y in add if lo <= y <= hi]
    return pre, interior, post


def main():
    CEN = ipums_years()
    PIPY = pip_years()
    micro = {cfg["pip"]: sorted(cfg["waves"]) for cfg in RUN.COUNTRIES.values()}

    # ---- idea #1: raw IPUMS coverage ----------------------------------------
    n_iso = len(CEN)
    n_samples = sum(len(v) for v in CEN.values())
    pre1990 = {iso: [y for y in ys if y < 1990] for iso, ys in CEN.items()}
    n_pre1990 = sum(len(v) for v in pre1990.values())
    iso_pre1990 = sum(1 for v in pre1990.values() if v)
    spans = {iso: max(ys) - min(ys) for iso, ys in CEN.items() if len(ys) >= 2}
    long_span = sum(1 for s in spans.values() if s >= 20)
    print("=== IDEA #1 — raw IPUMS fertility coverage (hh_grouping_ok) ===")
    print(f"  countries: {n_iso} | census samples: {n_samples}")
    print(f"  samples before 1990: {n_pre1990} across {iso_pre1990} countries")
    print(f"  countries with >=2 censuses spanning >=20 yrs: {long_span}")
    print(f"  earliest census per decade: "
          + ", ".join(f"{d}s:{sum(1 for ys in CEN.values() if any(d<=y<d+10 for y in ys))}"
                      for d in range(1960, 2030, 10)))

    # ---- idea #2A: extension points for our 23 micro countries --------------
    rows = []
    A_pts = A_pre = A_ctry = 0
    print("\n=== IDEA #2A — extra census years for the 23 micro countries ===")
    print(f"{'iso':4} {'consumption waves':30} {'IPUMS census yrs':28} pre/intr/post")
    for iso in sorted(micro):
        waves = micro[iso]
        cen = CEN.get(iso, [])
        pre, intr, post = new_points(cen, waves)
        nadd = len(pre) + len(intr) + len(post)
        if cen:
            print(f"{iso:4} {str(waves):30} {str(cen):28} "
                  f"{len(pre)}/{len(intr)}/{len(post)}"
                  + (f"  <-- back to {min(pre)}" if pre else ""))
        A_pts += nadd; A_pre += len(pre); A_ctry += (nadd > 0)
        rows.append(dict(group="A_micro", iso=iso, n_waves=len(waves),
                         n_census=len(cen), add_pre=len(pre),
                         add_interior=len(intr), add_post=len(post),
                         add_total=nadd,
                         census_years=";".join(map(str, cen)),
                         pre_years=";".join(map(str, pre))))
    print(f"  -> {A_pts} additional census-years across {A_ctry} micro countries; "
          f"{A_pre} of them PREDATE the first consumption survey")

    # ---- idea #2B: new countries (PIP survey exists, not in micro set) -------
    B_pts = B_ctry = B_single = 0
    cand = []
    for iso, cen in CEN.items():
        if iso in micro:
            continue
        srv = PIPY.get(iso, [])
        if not srv:
            continue                                # no anchor survey at all
        pre, intr, post = new_points(cen, srv)
        nadd = len(pre) + len(intr) + len(post)
        if nadd == 0:
            continue
        B_pts += nadd; B_ctry += 1
        single = len(srv) == 1
        B_single += single
        cand.append((iso, len(srv), single, nadd, cen, srv))
        rows.append(dict(group="B_new", iso=iso, n_waves=len(srv),
                         n_census=len(cen), add_pre=len(pre),
                         add_interior=len(intr), add_post=len(post),
                         add_total=nadd,
                         census_years=";".join(map(str, cen)),
                         pre_years=";".join(map(str, pre))))
    print("\n=== IDEA #2B — NEW countries: >=1 PIP survey + extra IPUMS years ===")
    print(f"  (needs ONE consumption micro per country, or a borrowed gradient)")
    print(f"{'iso':4} {'#PIPsrv':8} {'#extra':7} {'IPUMS census yrs'}")
    for iso, nsrv, single, nadd, cen, srv in sorted(cand, key=lambda x: -x[3]):
        flag = " (SINGLE survey)" if single else ""
        print(f"{iso:4} {nsrv:<8} {nadd:<7} {cen}{flag}")
    print(f"  -> {B_pts} extra census-years across {B_ctry} new countries "
          f"({B_single} of which have only ONE PIP survey — your exact case)")

    print("\n=== TOTAL idea-#2 reach ===")
    print(f"  rock-solid (micro already held): {A_pts} years / {A_ctry} countries")
    print(f"  potential (one micro to acquire): {B_pts} years / {B_ctry} countries")
    print(f"  combined: {A_pts + B_pts} extra (country,year) decomposition points "
          f"across {A_ctry + B_ctry} countries")

    pd.DataFrame(rows).to_csv(OUT / "ipums_extension_scan.csv", index=False)
    print("\nsaved out/ipums_extension_scan.csv")


if __name__ == "__main__":
    main()
