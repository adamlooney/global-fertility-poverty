"""p0_build_inputs.py — Assemble the Phase 0 prototype input table.

One row per (country, ref_year in {1990, 2019}) with:
  headcount/mean/gini at $3.00 (PIP, fill_gaps, national), reporting_pop,
  headcounts at $2.15/$4.20/$8.30 (validation),
  avg_hh_size (UN DESA, interpolated), u15_share (WPP via WB API),
  kbar = avg children (u15) per household = u15_share * avg_hh_size,
  abar = avg adults (15+) per household = avg_hh_size - kbar,
  dhs_ratio = TFR lowest/highest wealth quintile (latest DHS; imputed where absent).

Validation: identity-based kbar vs UN's directly observed avg_u15_all_hh.

Output: data/clean/p0_inputs.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "external"

COUNTRIES = ["IND", "CHN", "IDN", "BGD", "PAK", "NGA", "ETH", "BRA", "MEX",
             "VNM", "PHL", "EGY", "COD", "TZA", "KEN", "UGA", "MMR", "PER",
             "COL", "ZAF"]
YEARS = [1990, 2019]
MAIN_LINE = 3.00

# DHS-less countries: impute the TFR lowest/highest quintile ratio from peers.
DHS_IMPUTE = {
    "CHN": 1.50,   # one-child policy compressed the gradient; conservative
    "MEX": None,   # -> mean of COL, PER (LAC peers)
    "VNM": None,   # -> mean of PHL, IDN (SE Asia peers)
}


def wb_json_to_df(path: Path, value_name: str) -> pd.DataFrame:
    d = json.loads(path.read_text())
    rows = [(r["countryiso3code"], int(r["date"]), r["value"])
            for r in d[1] if r["value"] is not None]
    return pd.DataFrame(rows, columns=["iso3", "year", value_name])


def interp_at(g: pd.DataFrame, ycol: str, vcol: str, year: int) -> float:
    """Linear interpolation of vcol at year; clamped to nearest obs outside range."""
    g = g.dropna(subset=[vcol]).sort_values(ycol)
    if g.empty:
        return np.nan
    return float(np.interp(year, g[ycol], g[vcol]))


def main() -> None:
    pip = pd.read_csv(CLEAN / "pip_refyear_estimates.csv")
    pip = pip[pip.reporting_level == "national"]
    # fill_gaps rows carry no gini -> interpolate from the survey series
    # (linear in survey year, clamped to nearest survey outside the range)
    srv = pd.read_csv(CLEAN / "pip_survey_series.csv")
    srv = srv[srv.reporting_level == "national"]
    un = pd.read_csv(CLEAN / "un_household_size.csv")
    u15 = wb_json_to_df(ROOT / "data" / "external" / "wb_pop014_share.json", "u15_share")
    u15["u15_share"] /= 100.0
    dhs = pd.read_csv(CLEAN / "dhs_tfr_wealth.csv")

    # DHS gradient: latest survey per country, lowest/highest quintile TFR ratio
    wq = dhs[dhs.CharacteristicCategory == "Wealth quintile"].copy()
    ratios = {}
    for iso, g in wq.groupby("iso3"):
        last = g[g.SurveyYear == g.SurveyYear.max()]
        piv = last.set_index("CharacteristicLabel").Value
        if "Lowest" in piv and "Highest" in piv and piv["Highest"] > 0:
            ratios[iso] = float(piv["Lowest"] / piv["Highest"])
    DHS_IMPUTE["MEX"] = np.mean([ratios["COL"], ratios["PER"]])
    DHS_IMPUTE["VNM"] = np.mean([ratios["PHL"], ratios["IDN"]])
    ratios.update(DHS_IMPUTE)

    rows = []
    for iso in COUNTRIES:
        ug = un[un.iso3 == iso]
        ushare = u15[u15.iso3 == iso]
        for yr in YEARS:
            p = pip[(pip.country_code == iso) & (pip.reporting_year == yr)]
            main = p[p.poverty_line == MAIN_LINE]
            if main.empty:
                raise RuntimeError(f"no PIP row for {iso} {yr}")
            m = main.iloc[0]
            sg = srv[srv.country_code == iso]
            gini = interp_at(sg, "reporting_year", "gini", yr)
            gini_span = (int(sg.reporting_year.min()), int(sg.reporting_year.max()))
            hbar = interp_at(ug, "year", "avg_hh_size", yr)
            sh = interp_at(ushare, "year", "u15_share", yr)
            kbar = sh * hbar
            # validation: UN directly-observed avg u15 per hh at nearest year
            uobs = ug.dropna(subset=["avg_u15_all_hh"])
            if len(uobs):
                near = uobs.iloc[(uobs.year - yr).abs().argsort()[:1]]
                kbar_un, kbar_un_yr = float(near.avg_u15_all_hh.iloc[0]), int(near.year.iloc[0])
            else:
                kbar_un, kbar_un_yr = np.nan, -1
            row = {
                "iso3": iso, "year": yr,
                "headcount": m.headcount, "mean": m["mean"], "gini": gini,
                "gini_srv_min": gini_span[0], "gini_srv_max": gini_span[1],
                "pop": m.reporting_pop,
                "avg_hh_size": hbar, "u15_share": sh, "kbar": kbar,
                "abar": hbar - kbar,
                "kbar_un_obs": kbar_un, "kbar_un_year": kbar_un_yr,
                "dhs_ratio": ratios[iso],
                "dhs_imputed": iso in ("CHN", "MEX", "VNM"),
            }
            for line in [2.15, 4.20, 8.30]:
                sub = p[p.poverty_line == line]
                row[f"hc_{int(line * 100)}"] = (
                    sub.headcount.iloc[0] if len(sub) else np.nan)
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(CLEAN / "p0_inputs.csv", index=False)
    print(f"{len(out)} rows -> data/clean/p0_inputs.csv\n")

    print("=== INPUTS (kbar = children/hh; abar = adults/hh) ===")
    piv = out.pivot_table(index="iso3", columns="year",
                          values=["headcount", "kbar", "abar", "avg_hh_size"])
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(piv)

    print("\n=== VALIDATION: identity kbar vs UN-observed avg u15/hh (nearest yr) ===")
    chk = out.dropna(subset=["kbar_un_obs"]).copy()
    chk = chk[(chk.kbar_un_year - chk.year).abs() <= 5]
    chk["pct_dev"] = 100 * (chk.kbar - chk.kbar_un_obs) / chk.kbar_un_obs
    with pd.option_context("display.width", 160):
        print(chk[["iso3", "year", "kbar", "kbar_un_obs", "kbar_un_year",
                   "pct_dev"]].round(2).to_string(index=False))
    print(f"\nmedian |dev| = {chk.pct_dev.abs().median():.1f}%  "
          f"(within-5-years comparisons only, n={len(chk)})")


if __name__ == "__main__":
    main()
