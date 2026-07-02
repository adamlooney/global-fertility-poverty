"""03b_coverage.py — point 4: the master country-wave coverage table.

For every country and wave, record the survey identity, welfare concept (read
from PIP metadata via the runner config), the official PIP headcount used for
anchoring and the resulting rescale factor (flagged when |factor-1|>15%), the
weighted survey population against a reference total (World Bank SP.POP.TOTL),
children per household, and household/person/children counts. Merges the
per-country "coverage clock" (share of the 1990-2019 WPP child-share decline
inside the held survey window) so each row states how much of the transition the
surveys observe rather than extrapolate.

Reuses runner.load_anchored(collect=...) so the anchoring is identical to the
headline run; adds NO new anchoring logic. Output: out/coverage_table.csv.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_sp = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
runner = _ilu.module_from_spec(_sp); _sp.loader.exec_module(runner)

ROOT = _here.parent
OUT = ROOT / "out"
# UN WPP 2024 total population (all years 1950-2023; PopTotal in thousands).
WPP = (ROOT / "data" / "external" / "wpp"
       / "WPP2024_TotalPopulationBySex.csv.gz")

# Short survey labels for the table (the chained source per country; matches the
# config comments in 03_run_phase1.py).
SURVEY = {
    "mex": "ENIGH (incl. tradicional)", "per": "ENNIV/ENAHO",
    "ind": "NSS / HCES", "pak": "PIHS / HIES", "idn": "IFLS",
    "chn": "CHIP", "bra": "PNAD / PNADC", "nga": "GHS-P / NLSS",
    "eth": "HICES / ESS", "bfa": "EHCVM", "civ": "CILSS / EHCVM",
    "mli": "EHCVM", "ner": "EHCVM", "sen": "EHCVM", "phl": "FIES",
    "ken": "WMS / KIHBS", "gha": "GLSS", "rwa": "EICV", "tza": "HBS",
    "zaf": "PSLSD / IES / LCS", "uga": "UNPS", "mwi": "IHS",
    "egy": "HIECS",
}


def wpp_pop_lookup():
    """{(iso3, year): population} from UN WPP 2024 (medium variant, all years)."""
    out = {}
    for ch in pd.read_csv(WPP, usecols=["ISO3_code", "Variant", "Time",
                                        "PopTotal"], chunksize=500_000):
        ch = ch[(ch.Variant == "Medium") & ch.ISO3_code.notna()]
        for iso, yr, val in zip(ch.ISO3_code, ch.Time, ch.PopTotal):
            out[(iso, int(yr))] = float(val) * 1000.0   # thousands -> persons
    return out


def main():
    OUT.mkdir(exist_ok=True)
    pop = wpp_pop_lookup()
    clock = (pd.read_csv(OUT / "coverage_clock.csv")
             if (OUT / "coverage_clock.csv").exists() else pd.DataFrame())
    rows = []
    # The coverage set must equal the paper's country set (the iso column of
    # country_post1990_3.00.csv, which defines \nCountries). That set is the
    # subset of runner.COUNTRIES with post-1990 child rosters, so it drops PHL
    # (FIES has no usable child roster) and picks up EGY.
    paper_iso = set(pd.read_csv(OUT / "country_post1990_3.00.csv").iso)
    for iso, cfg in runner.COUNTRIES.items():
        if iso not in paper_iso:
            continue
        coll = []
        try:
            runner.load_anchored(iso, cfg, runner.LINE, quiet=True, collect=coll)
        except Exception as e:  # noqa: BLE001
            print(f"  {iso}: SKIP ({e})")
            continue
        rows.extend(coll)

    df = pd.DataFrame(rows)
    df["survey"] = df.iso3.map(SURVEY)
    # reference population: UN WPP medium at the survey year (cap at 2023, WPP end)
    iso_up = df.iso3.str.upper()
    df["ref_pop"] = [pop.get((c, min(y, 2023)), np.nan)
                     for c, y in zip(iso_up, df.year)]
    df["pop_vs_ref"] = df.survey_pop / df.ref_pop
    # < 0.1 = relative/self-weighting weights (survey "pop" ~ sample size; the
    # PIP anchor fixes levels); 0.1-0.85 or > 1.15 = a real frame/weight-vintage
    # mismatch (documented per-country); else the survey grosses to population.
    df["pop_flag"] = np.select(
        [df.pop_vs_ref.isna(),
         df.pop_vs_ref < 0.10,
         (df.pop_vs_ref < 0.85) | (df.pop_vs_ref > 1.15)],
        ["", "self-weighting", "POP off frame >15%"], default="")
    if not clock.empty:
        df = df.merge(clock[["iso3", "coverage"]].rename(
            columns={"coverage": "window_coverage"}),
            left_on=iso_up, right_on="iso3", how="left", suffixes=("", "_c"))
        df = df.drop(columns=[c for c in ("key_0", "iso3_c") if c in df])

    cols = ["iso3", "year", "survey", "welfare_concept", "pip_year",
            "pip_headcount", "anchor_factor", "anchor_match", "anchor_flag",
            "n_hh", "survey_pop", "survey_children", "kids_per_hh",
            "urban_share", "ref_pop", "pop_vs_ref", "pop_flag", "by_cell"]
    if "window_coverage" in df:
        cols.append("window_coverage")
    df = df[[c for c in cols if c in df]]
    df.to_csv(OUT / "coverage_table.csv", index=False)

    nflag = int((df.anchor_flag != "").sum())
    npop = int((df.pop_flag != "").sum())
    print(f"=== coverage table: {len(df)} country-waves, {df.iso3.nunique()} "
          f"countries ===")
    print(f"  anchor MISS (headcount off PIP >0.5pp, mass point): {nflag}")
    print(f"  survey pop off reference frame >15% flagged: {npop} "
          f"({sorted(set(df.loc[df.pop_flag!='', 'iso3']))})")
    print(f"  welfare concepts: "
          f"{df.welfare_concept.value_counts().to_dict()}")
    print("saved out/coverage_table.csv")


if __name__ == "__main__":
    main()
