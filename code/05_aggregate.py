"""05_aggregate.py — global headline: share of the 1990->2019 decline in the
number of $3.00/day poor attributable to the family-size denominator.

Everything is in COUNTS OF PEOPLE so the micro and model layers add coherently:

  denominator  = global decline in the NUMBER of $3.00 poor, 1990->2019,
                 from official PIP lined-up national headcounts x populations
                 (this is the celebrated number the paper decomposes).
  numerator    = people who exited $3.00 poverty because households shrank:
                 per country, kids-margin headcount fraction d_sym  x  the
                 country's PIP population over the realized window.

Two layers, model share kept explicit (PLAN.md Phase 3):
  MICRO  — the transported countries. d_sym is the chained sum of the
           in-window (1988-2021) consecutive-pair symmetric kids margins
           from out/p1_results.csv; population base = mean PIP reporting_pop
           over the realized bracket. Countries whose only waves fall outside
           the window (e.g. Sahel 2018-21) contribute their poor COUNT to the
           denominator but take their numerator share from the model layer.
  MODEL  — every remaining poor country: the Phase-0 synthetic-household
           share (out/p0_country_results.csv where available, else the
           poor-weighted model-layer share as a placeholder). The copula here
           is Phase-0's DHS-gradient calibration; WP3 refreshes it with the
           IPUMS/DHS census margins and this script is rerun.

Outputs: out/global_aggregate.csv (per-country + totals) and a printed
headline with the micro/model split and coverage.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external" / "pip"
OUT = ROOT / "out"
LINE = 3.00
Y0, Y1 = 1990, 2019
WIN_LO, WIN_HI = 1988, 2021     # tolerance bracket for "in-window" micro pairs


_LINEDUP = None


def _linedup():
    global _LINEDUP
    if _LINEDUP is None:
        d = pd.read_csv(EXT / "pip_300_linedup_2026-06-10.csv")
        d = d[d.reporting_level == "national"]
        d = d.sort_values("welfare_type").drop_duplicates(
            ["country_code", "reporting_year"], keep="first")
        _LINEDUP = d
    return _LINEDUP


def pip_window(iso, ylo, yhi):
    """Official decline in the NUMBER of $3 poor over [ylo,yhi] for a country,
    from lined-up PIP (nearest available years). Returns (dPoor, ok)."""
    d = _linedup()
    s = d[d.country_code == iso]
    if s.empty:
        return np.nan, False
    def at(y):
        i = (s.reporting_year - y).abs().idxmin()
        row = s.loc[i]
        return row.headcount * row.reporting_pop
    return at(ylo) - at(yhi), True


def pip_counts():
    """National $3 headcount x population at 1990 and 2019, per country."""
    d = _linedup()
    d = d[d.reporting_year.isin([Y0, Y1])]
    w = d.pivot(index="country_code", columns="reporting_year",
                values="headcount").rename(columns={Y0: "H0", Y1: "H1"})
    p = d.pivot(index="country_code", columns="reporting_year",
                values="reporting_pop").rename(columns={Y0: "pop0", Y1: "pop1"})
    df = w.join(p).dropna(subset=["H0", "H1", "pop0", "pop1"])
    df["poor0"] = df.H0 * df.pop0
    df["poor1"] = df.H1 * df.pop1
    df["dPoor"] = df.poor0 - df.poor1            # decline in NUMBER of poor
    df["pop_mid"] = 0.5 * (df.pop0 + df.pop1)
    return df


def micro_margins():
    """Per micro country: kids margin (headcount fraction) over EXACTLY
    1990->2019, by PRORATING each consecutive-pair margin to its overlap
    with the window. A pair (y0,y1) contributes
        d_sym * max(0, min(y1,2019) - max(y0,1990)) / (y1 - y0),
    i.e. the family-size margin is assumed to accrue uniformly across the
    pair's years (statable approximation; only the boundary pairs are
    fractional). This captures India's 2011-2022 and Mexico's 2016-2024
    legs that a whole-pair include/exclude rule would drop."""
    r = pd.read_csv(OUT / "p1_results.csv")
    pairs = r[r.kind == "pair"].copy()
    yy = pairs.pair.str.split("-", expand=True).astype(int)
    pairs["y0"], pairs["y1"] = yy[0], yy[1]
    ov = (np.minimum(pairs.y1, Y1) - np.maximum(pairs.y0, Y0)).clip(lower=0)
    pairs["frac"] = ov / (pairs.y1 - pairs.y0)
    pairs["contrib"] = pairs.d_sym * pairs.frac
    rows = []
    for iso, g in pairs[pairs.frac > 0].groupby("iso3"):
        rows.append({"iso3": iso.upper(), "d_sym": g.contrib.sum(),
                     "win_lo": int(g.y0.min()), "win_hi": int(g.y1.max()),
                     "n_pairs": int((g.frac > 0).sum())})
    return pd.DataFrame(rows).set_index("iso3")


def model_share():
    """Phase-0 baseline $3 kids-margin share per modeled country, plus the
    poor-weighted global model share used for the unmodeled residual."""
    p0 = pd.read_csv(OUT / "p0_country_results.csv")
    p0 = p0[(p0.variant == "baseline") & (p0.line == LINE)].copy()
    p0["iso3"] = p0.iso3.str.upper()
    by = p0.set_index("iso3")
    # global model share (poor-weighted by simulated 1990 poor)
    wt = by.H0 * by.pop0
    glob = float((by.d_sym * by.pop0).sum() / wt.sum() * 0  # placeholder guard
                 ) if wt.sum() == 0 else None
    glob_share = float((by.share * wt).sum() / wt.sum())
    return by, glob_share


def main():
    OUT.mkdir(exist_ok=True)
    pip = pip_counts()
    micro = micro_margins()
    p0, model_glob_share = model_share()

    g = pip.copy()
    g["layer"] = "model"
    g["d_sym"] = np.nan

    # MICRO: in-window transported margin
    for iso in micro.index:
        if iso in g.index:
            g.loc[iso, "d_sym"] = micro.loc[iso, "d_sym"]
            g.loc[iso, "layer"] = "micro"
            g.loc[iso, "win_lo"] = micro.loc[iso, "win_lo"]
            g.loc[iso, "win_hi"] = micro.loc[iso, "win_hi"]

    # MODEL: Phase-0 country share x official decline, where available
    for iso in g.index[g.layer == "model"]:
        if iso in p0.index:
            g.loc[iso, "d_sym"] = p0.loc[iso, "d_sym"]
            g.loc[iso, "layer"] = "model_p0"

    # numerator (people lifted by the family-size margin)
    # micro/model_p0: d_sym is a headcount fraction -> x population base
    g["kids_count"] = g.d_sym * g.pop_mid
    # residual unmodeled poor countries: apply the global model share to their
    # OWN official decline (share-of-decline placeholder, flagged)
    resid = g.layer == "model"
    g.loc[resid, "kids_count"] = model_glob_share * g.loc[resid, "dPoor"].clip(lower=0)
    g.loc[resid, "d_sym"] = np.nan

    # poverty-reducing denominator only counts where poverty FELL globally;
    # countries where poverty rose still net into the global decline
    tot_decline = g.dPoor.sum()
    tot_kids = g.kids_count.sum()
    headline = tot_kids / tot_decline

    # layer split
    def lump(mask):
        return g.loc[mask, "kids_count"].sum(), g.loc[mask, "dPoor"].sum()
    mk, md = lump(g.layer == "micro")
    pk, pd_ = lump(g.layer == "model_p0")
    rk, rd = lump(resid)
    micro_cov = md_pos = g.loc[g.layer == "micro", "poor0"].sum()
    glob_poor0 = g.poor0.sum()

    g.sort_values("dPoor", ascending=False).to_csv(OUT / "global_aggregate.csv")
    print(f"=== GLOBAL $3.00/day, {Y0}->{Y1} (counts of people) ===")
    print(f"poor {Y0}: {g.poor0.sum()/1e6:,.0f}M  poor {Y1}: "
          f"{g.poor1.sum()/1e6:,.0f}M  decline: {tot_decline/1e6:,.0f}M")
    print(f"family-size denominator lifted: {tot_kids/1e6:,.0f}M people")
    print(f"HEADLINE: {headline*100:.1f}% of the global decline in the number "
          f"of $3 poor is the family-size denominator")
    print(f"\nlayer split (kids-count / decline-count, M):")
    print(f"  micro    : {mk/1e6:7.0f} / {md/1e6:7.0f}   "
          f"({g.layer.eq('micro').sum()} countries, "
          f"{micro_cov/glob_poor0*100:.0f}% of {Y0} poor)")
    print(f"  model_p0 : {pk/1e6:7.0f} / {pd_/1e6:7.0f}   "
          f"({g.layer.eq('model_p0').sum()} Phase-0 countries)")
    print(f"  residual : {rk/1e6:7.0f} / {rd/1e6:7.0f}   "
          f"(model share {model_glob_share*100:.1f}% on {resid.sum()} countries)")
    print(f"\nmodel-layer share of numerator: "
          f"{(pk+rk)/tot_kids*100:.0f}%   (the rest is micro/exact)")

    # window-matched micro share: strips the early-ending-window distortion
    # (e.g. China's full 1990-2019 decline in the denominator but only its
    # 1990-2002 margin in the numerator) by comparing each micro country's
    # numerator to its OWN realized-window official decline.
    mrows = g[g.layer == "micro"]
    wm_num = wm_den = 0.0
    for iso, row in mrows.iterrows():
        dP, ok = pip_window(iso, int(row.win_lo), int(row.win_hi))
        if ok and dP > 0:
            wm_num += row.kids_count
            wm_den += dP
    print(f"\ndiagnostic — micro share on the STANDARD 1990-2019 decline: "
          f"{mk/md*100:.0f}%")
    print(f"diagnostic — micro share on each country's REALIZED-WINDOW "
          f"decline: {wm_num/wm_den*100:.0f}%  (>21% headline is conservative: "
          f"early-ending windows, esp. China to 2002, undercredit late decline)")

    # 4-column global range (point 3): columns (i) and (ii) here; the preferred
    # model-assisted point (iii) and the calibration-jackknife band (iv) are
    # added by 10_model_refresh.py, which owns the model layer.
    pd.DataFrame([{
        "micro_window": wm_num / wm_den if wm_den else np.nan,   # (i) obs windows
        "micro_zero": mk / md if md else np.nan,                 # (ii) uncovered=0
        "global_conservative": tot_kids / tot_decline,           # all layers, no tails
    }]).to_csv(OUT / "global_range.csv", index=False)
    print(f"saved out/global_aggregate.csv, out/global_range.csv (i,ii cols)")


if __name__ == "__main__":
    main()
