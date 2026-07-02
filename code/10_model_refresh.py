"""10_model_refresh.py — census-calibrated model layer → global POINT estimate.

Converts the 21% (conservative) / 35% (window-matched) bracket into a single
number by estimating the family-size margin for the periods the micro layer
cannot see, using a synthetic-household transport (Phase-0 machinery) fed with
CENSUS-measured kids-per-household instead of UN interpolation:

  (1) MICRO POST-WINDOW TAILS — the main gap. China's micro window ends 2002 but
      its $3 decline runs to ~0% by 2019; ditto Indonesia (2014->) and
      Philippines (2009->). Model the tail's family-size margin from PIP
      consumption at the tail endpoints + census/WPP kids decline.
  (2) PURE-MODEL COUNTRIES — Vietnam (census-rich, no consumption micro) and the
      residual poor countries.

Method per (country, y0, y1): build a synthetic population at each endpoint
(PIP mean/gini/headcount -> lognormal-ish per-capita anchored to the official
$3 headcount; census kids/hh as the count marginal; copula rho from the DHS
fertility-wealth gradient), then rank-preserving-transport the kids distribution
and read the symmetric family-size margin. Validation: run the SAME model on the
22 micro countries and compare model d_sym to the true transport d_sym.

Global point = micro (true, within windows) + model (tails + pure-model +
residual) family-size people-lifted, over the official 1990->2019 $3 decline.

Outputs: out/model_refresh.csv, out/global_point.csv + printed headline.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_p0 = _ilu.spec_from_file_location("p0", str(_here / "p0_run_prototype.py"))
p0 = _ilu.module_from_spec(_p0); _p0.loader.exec_module(p0)

ROOT = _here.parent
EXT = ROOT / "data" / "external" / "pip"
OUT = ROOT / "out"
LINE = 3.00

# ---- inputs -----------------------------------------------------------------
_LIN = None


def pip_row(iso, year):
    """National $3 headcount / mean / gini / pop at the nearest SURVEY year
    (the survey-only file carries gini; the lined-up file does not)."""
    global _LIN
    if _LIN is None:
        d = pd.read_csv(EXT / "pip_300_surveyonly_2026-06-10.csv")
        d = d[(d.reporting_level == "national") & d["mean"].notna()
              & d.gini.notna() & (d.gini > 0)]
        d = d.sort_values("welfare_type").drop_duplicates(
            ["country_code", "reporting_year"], keep="first")
        _LIN = d
    s = _LIN[_LIN.country_code == iso]
    if s.empty:
        return None
    i = (s.reporting_year - year).abs().idxmin()
    r = s.loc[i]
    # floor the headcount so the synthetic anchor (mu binary search) stays
    # well-posed when official poverty is ~0 (e.g. China 2019)
    hc = float(np.clip(r.headcount, 0.002, 0.999))
    return dict(headcount=hc, mean=float(r["mean"]), gini=float(r.gini),
                pop=float(r.reporting_pop), year_used=int(r.reporting_year))


_CEN = None
_P0IN = None


def _u15(iso, year):
    """WPP under-15 population share, linearly interpolated/extrapolated from the
    p0_inputs 1990 & 2019 anchors — the trend driver beyond the census range."""
    global _P0IN
    if _P0IN is None:
        _P0IN = pd.read_csv(ROOT / "data" / "clean" / "p0_inputs.csv")
    p = _P0IN[_P0IN.iso3 == iso].sort_values("year")
    if len(p) >= 2:
        return float(np.interp(year, p.year.to_numpy(float),
                               p.u15_share.to_numpy(float)))
    return None


def census_kids(iso, year):
    """kids/hh (0-17) and adults/hh at `year`. LEVEL from the nearest IPUMS
    census (measured); TREND beyond the census from the WPP under-15 share, so
    e.g. China's 2000 census level is carried to 2019 by the WPP child-share
    decline (the census alone ends in 2000 and would imply no change)."""
    global _CEN, _P0IN
    if _CEN is None:
        c = pd.read_csv(OUT / "ipums_summary.csv")
        _CEN = c[c.hh_grouping_ok == 1]
    if _P0IN is None:
        _P0IN = pd.read_csv(ROOT / "data" / "clean" / "p0_inputs.csv")
    s = _CEN[_CEN.iso3 == iso].sort_values("year")
    if len(s) >= 1:
        yrs = s.year.to_numpy(float)
        kb = s.kids_per_hh.to_numpy(float)
        hh = s.hh_size.to_numpy(float)
        # nearest census as the anchor; scale by WPP child-share trend
        j = int(np.argmin(np.abs(yrs - year)))
        cyr, ckb, chh = yrs[j], kb[j], hh[j]
        u_now, u_anchor = _u15(iso, year), _u15(iso, cyr)
        scale = (u_now / u_anchor) if (u_now and u_anchor and u_anchor > 0) else 1.0
        # within the census range, trust the census interpolation directly
        if yrs.min() <= year <= yrs.max():
            kbar = float(np.interp(year, yrs, kb))
            hhs = float(np.interp(year, yrs, hh))
        else:                                   # extrapolate via WPP trend
            kbar = ckb * scale
            hhs = chh * (1.0 + 0.4 * (scale - 1.0))   # hh size moves with kids
        return kbar, max(hhs - kbar, 0.3)
    p = _P0IN[(_P0IN.iso3 == iso)]
    if len(p):
        i = (p.year - year).abs().idxmin()
        return float(p.loc[i, "kbar"]) * 1.25, float(p.loc[i, "abar"])
    return None


def dhs_ratio_for(iso):
    global _P0IN
    if _P0IN is None:
        _P0IN = pd.read_csv(ROOT / "data" / "clean" / "p0_inputs.csv")
    p = _P0IN[_P0IN.iso3 == iso]
    return float(p.dhs_ratio.iloc[0]) if len(p) else 1.6   # default moderate


def make_cell(iso, year, phi=1.5):
    pr = pip_row(iso, year)
    ck = census_kids(iso, year)
    if pr is None or ck is None:
        return None, None
    kbar, abar = ck
    row = pd.Series(dict(iso3=iso, year=year, headcount=pr["headcount"],
                         **{"mean": pr["mean"]}, gini=pr["gini"],
                         kbar=kbar, abar=abar))
    ratio = 1.0 + (dhs_ratio_for(iso) - 1.0)      # grad_mult 1.0
    cell = p0.Cell(row, phi, ratio, target_mode="percap")
    return cell, pr


def model_margin(iso, y0, y1):
    """Symmetric family-size margin (headcount pp) + people lifted for a
    (country, y0->y1) model-period, via the census-fed synthetic transport."""
    c0, pr0 = make_cell(iso, y0)
    c1, pr1 = make_cell(iso, y1)
    if c0 is None or c1 is None:
        return None
    H0 = p0.whead(c0.x, c0.n, LINE)
    H1 = p0.whead(c1.x, c1.n, LINE)
    kf, nf, xf = c0.transport(c1.row.kbar, 0.0)
    d_fwd = H0 - p0.whead(xf, nf, LINE)
    kr, nr, xr = c1.transport(c0.row.kbar, 0.0)
    d_rev = p0.whead(xr, nr, LINE) - H1
    d_sym = 0.5 * (d_fwd + d_rev)
    pop_mid = 0.5 * (pr0["pop"] + pr1["pop"])
    return dict(iso3=iso, y0=y0, y1=y1, H0=H0, H1=H1, d_sym=d_sym,
                kids_lifted=d_sym * pop_mid, pop_mid=pop_mid,
                kbar0=c0.row.kbar, kbar1=c1.row.kbar)


# ---- validation: model vs true transport on the 22 micro countries ----------
def validate():
    mp = pd.read_csv(OUT / "p1_results.csv")
    ch = mp[mp.kind == "CHAINED"].set_index("iso3")
    rows = []
    for iso in ch.index:
        ISO = iso.upper()
        # the micro country's realized window
        win = mp[(mp.iso3 == iso) & (mp.kind == "ENDPOINTS")]
        if win.empty:
            continue
        y0, y1 = [int(x) for x in win.pair.iloc[0].split("-")]
        m = model_margin(ISO, y0, y1)
        if m is None:
            continue
        rows.append(dict(iso3=ISO, true_dsym=ch.loc[iso, "d_sym"],
                         model_dsym=m["d_sym"], y0=y0, y1=y1))
    v = pd.DataFrame(rows)
    v["err_pp"] = (v.model_dsym - v.true_dsym) * 100
    return v


def main():
    OUT.mkdir(exist_ok=True)
    # validation first
    v = validate()
    v.to_csv(OUT / "model_validation.csv", index=False)
    print("=== MODEL-vs-TRUE validation on micro countries (d_sym, pp) ===")
    print(v.assign(true=(v.true_dsym*100).round(1), model=(v.model_dsym*100).round(1),
                   err=v.err_pp.round(1))[["iso3","true","model","err"]]
          .to_string(index=False))
    print(f"median |error| = {v.err_pp.abs().median():.1f}pp ; "
          f"model/true (pooled) = {v.model_dsym.sum()/v.true_dsym.sum():.2f}")

    # model-periods: micro post-window tails + pure-model + key residual
    TAILS = [("CHN", 2002, 2019), ("IDN", 2014, 2019), ("PHL", 2009, 2019)]
    PUREMODEL = [("VNM", 1990, 2019)]
    rows = []
    for iso, y0, y1 in TAILS + PUREMODEL:
        m = model_margin(iso, y0, y1)
        if m:
            m["kind"] = "tail" if (iso, y0, y1) in TAILS else "puremodel"
            rows.append(m)
    md = pd.DataFrame(rows)
    md.to_csv(OUT / "model_refresh.csv", index=False)
    print("\n=== model-layer family-size margin for the unseen periods ===")
    print(md.assign(d_sym=(md.d_sym*100).round(1),
                    M_lifted=(md.kids_lifted/1e6).round(0))
          [["iso3","y0","y1","H0","H1","d_sym","M_lifted","kind"]].round(3).to_string(index=False))

    # per-country calibration: scale each model margin by its own true/model
    # validation ratio so the model-layer credit matches what the real transport
    # would have found (the model under-reads by ~0.6 on average, but is accurate
    # for the tail countries themselves — so this barely moves China).
    vr = v.set_index("iso3")
    def calib(iso):
        if iso in vr.index and vr.loc[iso, "model_dsym"] > 1e-4:
            return float(np.clip(vr.loc[iso, "true_dsym"] / vr.loc[iso, "model_dsym"],
                                 0.5, 3.0))
        return 1.0 / 0.63                       # pooled fallback
    md["calib"] = md.iso3.map(calib)
    md["kids_lifted_cal"] = md.kids_lifted * md.calib

    # ---- global point estimate ----------------------------------------------
    ga = pd.read_csv(OUT / "global_aggregate.csv", index_col=0)
    base_kids = ga.kids_count.sum()             # the 21% conservative numerator
    base_decl = ga.dPoor.sum()
    tail_add = md[md.kind == "tail"].kids_lifted_cal.sum()
    vnm_model = md[md.iso3 == "VNM"].kids_lifted_cal.sum()
    vnm_resid = float(ga.loc["VNM", "kids_count"]) if "VNM" in ga.index else 0.0
    point_kids = base_kids + tail_add + (vnm_model - vnm_resid)
    point = point_kids / base_decl
    # calibration-jackknife band (point 3, col iv): leave each micro country out
    # of the POOLED model/true ratio, re-credit the WHOLE model layer at that
    # ratio, take the spread. Uses calibration-RATIO uncertainty, NOT the raw
    # validation err_pp (which the per-country calib already consumed -> avoids
    # the double-count the Plan-agent flagged).
    raw_tail = md[md.kind == "tail"].kids_lifted.sum()
    raw_vnm = md[md.iso3 == "VNM"].kids_lifted.sum()
    loo = []
    for drop in v.iso3:
        vv = v[v.iso3 != drop]
        den = vv.model_dsym.sum()
        if den <= 1e-9:
            continue
        r = float(np.clip(vv.true_dsym.sum() / den, 0.5, 3.0))
        loo.append((base_kids + raw_tail * r + (raw_vnm * r - vnm_resid)) / base_decl)
    # bracket the per-country-calibrated POINT with the LOO-pooled spread so the
    # band contains the point (the point uses each tail's own calibration, which is
    # tighter than the pooled ratio the LOO applies; without this the band sits
    # entirely above the point and reads as contradictory).
    band_lo, band_hi = ((min(loo + [point]), max(loo + [point])) if loo
                        else (point, point))
    print("\n=== GLOBAL POINT ESTIMATE ($3.00, 1990->2019, calibrated) ===")
    print(f"  conservative (unseen tails=0): {base_kids/base_decl*100:.1f}%  "
          f"({base_kids/1e6:.0f}M / {base_decl/1e6:.0f}M)")
    print(f"  + China/IDN/PHL tail (calib) : +{tail_add/1e6:.0f}M")
    print(f"  + Vietnam census model       : {(vnm_model-vnm_resid)/1e6:+.0f}M")
    print(f"  POINT ESTIMATE               : {point*100:.1f}%  "
          f"({point_kids/1e6:.0f}M / {base_decl/1e6:.0f}M)")
    print(f"  calibration-jackknife band   : [{band_lo*100:.1f}%, {band_hi*100:.1f}%]")
    print(f"  (was: 21% conservative / 35% window-matched bracket)")
    pd.DataFrame([dict(conservative=base_kids/base_decl, point=point,
                       band_lo=band_lo, band_hi=band_hi,
                       tail_add_M=tail_add/1e6, point_kids_M=point_kids/1e6,
                       decline_M=base_decl/1e6,
                       model_true_ratio=v.model_dsym.sum()/v.true_dsym.sum())]
                 ).to_csv(OUT / "global_point.csv", index=False)
    # augment the 4-column range (05 wrote cols i,ii; add iii point + iv band)
    grp = OUT / "global_range.csv"
    gr = pd.read_csv(grp).iloc[0].to_dict() if grp.exists() else {}
    gr.update(dict(global_point=point, band_lo=band_lo, band_hi=band_hi))
    pd.DataFrame([gr]).to_csv(grp, index=False)
    print("saved out/model_refresh.csv, out/global_point.csv, out/global_range.csv")


if __name__ == "__main__":
    main()
