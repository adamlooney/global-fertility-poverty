"""p2_coverage_clock.py — coverage-clock diagnostic.

For each micro country: what share of the 1990-2019 decline in the under-18
population share (WPP 2024, proxy for the children-per-household margin)
falls INSIDE the survey window we actually hold?

  coverage = [s(max(w0,1990)) - s(min(w1,2019))] / [s(1990) - s(2019)]

where s(t) = pop(age 0-17, t) / pop(t) and (w0, w1) is the survey window.
Also reports the window itself and pre/post-window truncation. Answers the
referee question "your surveys start in 2004 — how much of the transition
do you miss?" quantitatively, and ranks the early-wave backfill targets.

Output: out/coverage_clock.csv + printed table.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WPP = (ROOT / "data" / "external" / "wpp" /
       "WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz")
OUT = ROOT / "out"

# survey windows actually held & anchored (chained legs in 03_run_phase1.py)
WINDOWS = {
    "IND": (1987, 2022), "CHN": (1988, 2002), "IDN": (1993, 2014),
    "PAK": (2004, 2024), "BGD": (2011, 2018),  # BIHS, rural-only (model layer)
    "BRA": (1981, 2023), "MEX": (2008, 2024), "PER": (2004, 2023),
    "NGA": (2010, 2018), "ETH": (1999, 2021), "KEN": (2005, 2015),
    "GHA": (2005, 2016), "TZA": (2011, 2017), "RWA": (2016, 2023),
    "PHL": (1985, 1991), "BFA": (2018, 2021), "CIV": (2018, 2021),
    "MLI": (2018, 2021), "NER": (2018, 2021), "SEN": (2018, 2021),
}


def main() -> None:
    iso = list(WINDOWS)
    usecols = ["ISO3_code", "Time", "AgeGrp", "PopTotal"]
    chunks = []
    for ch in pd.read_csv(WPP, usecols=usecols, chunksize=2_000_000):
        chunks.append(ch[ch.ISO3_code.isin(iso)])
    d = pd.concat(chunks)
    d["AgeGrp"] = pd.to_numeric(d.AgeGrp.replace("100+", 100))
    tot = d.groupby(["ISO3_code", "Time"]).PopTotal.sum()
    kid = d[d.AgeGrp <= 17].groupby(["ISO3_code", "Time"]).PopTotal.sum()
    s = (kid / tot).rename("share").reset_index()

    rows = []
    for c, (w0, w1) in WINDOWS.items():
        sc = s[s.ISO3_code == c].set_index("Time").share
        w1c = min(w1, int(sc.index.max()))          # WPP ends 2023
        s90, s19 = sc[1990], sc[2019]
        a, b = max(w0, 1990), min(w1c, 2019)
        full = s90 - s19
        inside = sc[a] - sc[b] if a < b else 0.0
        rows.append({
            "iso3": c, "win_start": w0, "win_end": w1,
            "s_1990": round(s90, 4), "s_2019": round(s19, 4),
            "decline_1990_2019_pp": round(100 * full, 2),
            "inside_window_pp": round(100 * inside, 2),
            "coverage": round(inside / full, 3) if abs(full) > 1e-9 else None,
            "missed_pre1990s_pp": round(100 * (s90 - sc[a]), 2),
            "missed_post_pp": round(100 * (sc[b] - s19), 2),
            "extra_pre1990_pp":
                round(100 * (sc[w0] - s90), 2) if w0 < 1990 else 0.0,
            "extra_post2019_pp":
                round(100 * (s19 - sc[w1c]), 2) if w1c > 2019 else 0.0,
        })
    out = pd.DataFrame(rows).sort_values("coverage")
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "coverage_clock.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
