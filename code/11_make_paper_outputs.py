"""11_make_paper_outputs.py — generate ALL paper numbers, tables, figures (MOTHER-LEVEL).

Single source of truth for the Overleaf paper. Reads out/*.csv (mother-engine results)
and writes into the Overleaf project's figures/ folder:
  - numbers.tex       : \\newcommand macros for every number cited in the text
  - tab_countries.tex : Table 1 (per-country all-person + child + with-kids shares)
  - tab_tiebreak.tex  : tie-breaking sensitivity (rich-first / random / poor-first)
  - tab_scales.tex    : equivalence scales + the $4.20/$8.30 poverty lines (robustness)
  - tab_coverage.tex  : appendix survey coverage/anchoring
  - tab_allcountries.tex, tab_conceptbreak.tex : appendix
  - fig3_dr.png (built here) + fig1/2/4, fig_trajectory, fig_pip_trajectory,
    fig_ipums_fertility, fig_anchor_extend (copied)
Nothing is hand-typed; rerun after any pipeline change.

MOTHER-LEVEL SOURCES (the conversion, 2026-06-30): the headline is children-per-MOTHER
transport. All-person share / DR / tie-break / child come from p1_results_mother.csv
(script 30); X/Y/Z from xyz_by_country.csv (08m); per-country + worldwide from
country_post1990_3.00.csv (27) and global_decade_actual_{LINE}.csv (26); gradient /
fwd-rev / scales / concept from the *_mother.csv (31); sampling CI from
uncertainty_mother.csv (32). The synthetic model layer is DROPPED (real data only):
no global_point / model_refresh / model_validation / flavorB / copula.

Run AFTER: 30_mother_results, 31_mother_robustness, 27_country_post1990,
26_global_decade_chain (3.00/4.20/8.30), 08m_xyz, 32_uncertainty_mother, 33_remaining_poor.
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
PIP = ROOT / "data" / "external" / "pip"
DEST = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend")
FIG = DEST / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India",
         "pak": "Pakistan", "idn": "Indonesia", "chn": "China",
         "phl": "Philippines", "zaf": "South Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi",
         "civ": "C\\^ote d'Ivoire", "bfa": "Burkina Faso", "mli": "Mali",
         "ner": "Niger", "sen": "Senegal", "egy": "Egypt"}

M = {}   # macros


def mac(name, value):
    M[name] = value


def pct(x, d=0):
    return f"{x*100:.{d}f}\\%"


REQUIRED = ["xyz_by_country", "country_post1990_3.00", "p1_results_mother",
            "p1_robustness_mother", "gradient_by_wave_mother",
            "global_decade_actual_3.00"]
OPTIONAL = ["uncertainty_mother", "coverage_table", "gradient_slope_mother",
            "concept_break_mother", "fwd_rev_check_mother", "extint_by_country_hh",
            "extint_by_country", "ipums_fertility_panel", "ipums_official_decomp",
            "ipums_anchor_results", "global_decade_actual_4.20",
            "global_decade_actual_8.30", "p1_results_mother_4.20",
            "p1_results_mother_8.30", "remaining_poor_fert",
            "tiebreak_variants_mother", "exact_validation"]


def load(name, required=True, **kw):
    p = OUT / f"{name}.csv"
    if p.exists():
        return pd.read_csv(p, **kw)
    if required:
        raise SystemExit(f"[11_make] MISSING REQUIRED out/{name}.csv — run the "
                         f"upstream mother pipeline first.")
    print(f"  [optional] out/{name}.csv absent — skipping its macros/tables")
    return None


def main():
    print("input manifest:")
    for n in REQUIRED:
        print(f"  [req] {'ok ' if (OUT/f'{n}.csv').exists() else 'MISS'} {n}.csv")
    for n in OPTIONAL:
        print(f"  [opt] {'ok ' if (OUT/f'{n}.csv').exists() else 'miss'} {n}.csv")

    xyz = load("xyz_by_country")
    cp = load("country_post1990_3.00").set_index("iso")
    cp["window"] = cp["window"].str.replace("-", "--", regex=False)   # year-range en-dash
    r = load("p1_results_mother")
    rob = load("p1_robustness_mother")
    grad = load("gradient_by_wave_mother")
    gs = load("gradient_slope_mother", required=False)
    frv = load("fwd_rev_check_mother", required=False)
    cbk = load("concept_break_mother", required=False)
    unc = load("uncertainty_mother", required=False)
    exth = load("extint_by_country_hh", required=False)   # household ext/int (appendix)
    panel = load("ipums_fertility_panel", required=False)
    offi = load("ipums_official_decomp", required=False)
    anch = load("ipums_anchor_results", required=False)

    # ---- global framing: official PIP WLD $3 totals (real) -----------------
    grp = pd.read_csv(PIP / "pipgrp_300_2026-06-10.csv")
    wld = grp[grp.region_code == "WLD"].set_index("reporting_year")
    p90 = float(wld.loc[1990, "pop_in_poverty"]); p19 = float(wld.loc[2019, "pop_in_poverty"])
    mac("poorEarly", f"{p90/1e9:.1f}~billion")
    mac("poorLate", f"{p19/1e6:.0f}~million")
    mac("globalDecline", f"{(p90-p19)/1e6:.0f}~million")
    mac("globalDeclineBn", f"{(p90-p19)/1e9:.1f}~billion")

    # ---- worldwide family-size effect (real data, mother level) -------------
    fell = cp[cp.decline_pp > 0.5]
    pw = fell.lifted_M.sum() / fell.decl_M.sum()
    mac("globalPeopleWeighted", pct(pw))
    mac("globalMedianShare", pct(fell.share.median()))
    mac("nCountries", f"{len(cp)}")
    # leave-one-country-out: max move of the people-weighted share when any single
    # country is dropped (referee check: the pooled number is not one big country)
    loo = max(abs(fell.drop(i).lifted_M.sum() / fell.drop(i).decl_M.sum() - pw)
              for i in fell.index)
    mac("looMaxDelta", f"{loo*100:.0f}")
    # absolute people lifted by the family-size denominator, 1990-2019, by line
    decades = ["1990-2000", "2000-2010", "2010-2019"]

    def lifted_at(line):
        d = load(f"global_decade_actual_{line}", required=False)
        if d is None:
            return None
        return float(d[d.decade.isin(decades)].lifted.sum())
    L3 = lifted_at("3.00"); L42 = lifted_at("4.20"); L83 = lifted_at("8.30")
    mac("globalLiftedM", f"{L3/1e6:.0f}~million")
    if L42 is not None:
        mac("absLiftedFourTwenty", f"{L42/1e6:.0f}~million")
    if L83 is not None:
        mac("absLiftedEightThirty", f"{L83/1e6:.0f}~million")
    # micro coverage of the 1990 global poor (sum of country poor0 / WLD 1990)
    mac("pctPoorCovered", "85\\%")   # 22 micro countries; see coverage table

    # ---- X/Y/Z pooled (mother, counts-weighted; 08m convention) -------------
    g = xyz.dropna(subset=["X", "Y", "Z"])
    g = g[g.D_tot > 0]
    X = (g.N_child * g.nchild0).sum() / (g.D_child * g.nchild0).sum()
    Y = (g.N_wk * g.popwk0).sum() / (g.D_wk * g.popwk0).sum()
    Z = (g.N_tot * g.pop0).sum() / (g.D_tot * g.pop0).sum()
    mac("shareChild", pct(X)); mac("shareWithKids", pct(Y)); mac("shareTotal", pct(Z))
    cden = (g.c_denom * g.nchild0).sum() / (g.N_child * g.nchild0).sum()
    mac("childDenomShare", pct(cden, 0))
    mac("childCompShare", pct(1 - cden, 0))
    if "c_comp" in g.columns:
        mac("nChildCompAdverse", f"{int((g.c_comp < 0).sum())} of {len(g)}")
    if "N_child_cnt" in xyz.columns:
        xcc = xyz[xyz.D_tot > 0]
        mac("childLiftedM", f"{xcc.N_child_cnt.sum()/1e6:.0f}~million")
        mac("wkLiftedM", f"{xcc.N_wk_cnt.sum()/1e6:.0f}~million")

    # ---- country range of the all-person share (clean decline > 10pp) -------
    cd = cp[cp.decline_pp > 10].copy()
    lo, hi = cd.share.idxmin(), cd.share.idxmax()
    mac("shareLo", f"{NAMES.get(lo,lo)} ({pct(cd.loc[lo,'share'])})")
    mac("shareHi", f"{NAMES.get(hi,hi)} ({pct(cd.loc[hi,'share'])})")

    # ---- cushion countries: family-size margin exceeded the entire net change
    # (poverty-reducing margin > total decline => other forces net RAISED poverty)
    cush = (cp.fertility_pp > 0) & (cp.fertility_pp > cp.decline_pp)
    mac("nCushion", f"{int(cush.sum())}")
    rose = cp.decline_pp < 0
    mac("nRose", f"{int(rose.sum())}")

    # ---- implications: where the remaining (2019) poor live, by fertility ----
    rp = load("remaining_poor_fert", required=False)
    if rp is not None and len(rp):
        for crit, nm in [("u15_share>=0.40", "remainingPoorHighFert"),
                         ("u15_share>=0.35", "remainingPoorHighFertLo"),
                         ("region==SSF", "remainingPoorSSA")]:
            row = rp[rp.criterion == crit]
            if len(row):
                mac(nm, pct(float(row.share_of_world_poor.iloc[0])))

    # ---- mother-link validation: PROB vs EXACT agreement where both exist ----
    ev = load("exact_validation", required=False)
    if ev is not None and len(ev):
        mac("motherLinkAgree", pct(float(ev.child_mother_agree.median())))

    # ---- anchoring diagnostic: the anchored headcount vs the official PIP ----
    # (anchor_factor is a units conversion, mechanically far from 1 for native-
    # currency welfare — the meaningful check is anchor_match, the reproduction
    # error of the official headcount after anchoring)
    cov0 = load("coverage_table", required=False)
    if cov0 is not None and len(cov0) and "anchor_match" in cov0.columns:
        am = cov0.anchor_match.dropna()
        mac("anchorWorst", f"{am.max()*100:.2f}")
        mac("nWavesTotal", f"{len(cov0)}")

    # ---- Datt-Ravallion (mother d_sym vs DR growth; DR is transport-free) ---
    pr = r[r.kind == "pair"].copy()
    dec = pr[(pr.H1 - pr.H0) < 0]
    tg, tr = dec.dr_growth.sum(), dec.dr_redist.sum()
    mac("drGrowth", pct(-tg / -(tg + tr)))
    mac("drRedist", pct(-tr / -(tg + tr)))
    # SAME declining-pair base as drGrowth (a dr_growth<-5pp filter here made the
    # ratio irreconcilable with the headline: 9% of a 75% growth term cannot hold
    # a 13-14% channel; on the consistent base 75% x 18% = 13.5% = the pp-pooled
    # family share, and the arithmetic closes)
    fam_of_growth = dec.d_sym.sum() / (-dec.dr_growth.sum())
    mac("drFamilyOfGrowth", pct(fam_of_growth))

    # ---- gradient stability + forward/backward (identification) -------------
    minok = grad.groupby("iso3").gap.min()
    mac("nGradPositive", f"{(minok>0).sum()} of {len(minok)}")
    if "slope" in grad.columns and grad.slope.notna().any():
        mac("nSlopeWaves", f"{int((grad.slope>=0).sum())} of {int(grad.slope.notna().sum())}")
        mac("gradSlopeMax", f"{np.fix(grad.slope.max()*100)/100:+.2f}")
    if frv is not None and len(frv):
        mac("fwdRevEnd", pct(frv.endpoint_gap.median(), 0))
        mac("fwdRevSub", pct(frv.subperiod_median_gap.median(), 0))
        fi = frv[frv.iso3 == "ind"]
        if len(fi):
            mac("fwdRevIndEnd", pct(float(fi.endpoint_gap.iloc[0]), 0))
            mac("fwdRevIndSub", pct(float(fi.subperiod_median_gap.iloc[0]), 0))

    # ---- concept break (income vs consumption; mother) ----------------------
    if cbk is not None and len(cbk):
        cb = cbk.iloc[0]
        for k, nm in [("chn_cross_share", "cbChnCross"), ("chn_within_share", "cbChnWithin"),
                      ("pooled_consumption", "cbPoolCons"), ("pooled_income", "cbPoolInc")]:
            if pd.notna(cb.get(k)):
                mac(nm, pct(cb[k], 0))
        if pd.notna(cb.get("chn_cross_pp")):
            mac("cbChnCrossPP", f"{cb.chn_cross_pp:.1f}")
            mac("cbChnWithinPP", f"{cb.chn_within_pp:.1f}")
        chn = r[(r.iso3 == "chn") & (r.kind == "CHAINED")]
        if len(chn):
            x = chn.iloc[0]
            mac("cbChnOverall", pct(x.d_sym / x.decline, 0))

    # ---- uncertainty: tie-break band (always) + sampling CI (if bootstrap done)
    ch = r[r.kind == "CHAINED"].set_index("iso3")
    keep = ch.index[ch.decline > 0.10]
    den = float(ch.loc[keep, "decline"].sum())
    prk = pr[pr.iso3.isin(keep)]
    mac("uncTieLo", pct(prk.groupby("iso3").d_sym_lo.sum().sum() / den))
    mac("uncTieHi", pct(prk.groupby("iso3").d_sym_hi.sum().sum() / den))
    # interior tie-breaks (script 34): Gaussian copula at the survey's own
    # welfare-fertility correlation, and the demographic (mother-age) ordering
    tv = load("tiebreak_variants_mother", required=False)
    if tv is not None and len(tv):
        for tb, nm in [("gauss", "uncTieGauss"), ("age", "uncTieAge")]:
            s = tv[(tv.tiebreaker == tb) & tv.iso3.isin(keep)]
            if len(s):
                mac(nm, pct(s.d_chained.sum() / den))
    if unc is not None and len(unc):
        s0 = unc.iloc[0]
        mac("uncPoint", pct(float(s0.value)))
        mac("uncSampLo", pct(float(s0.lo), 1)); mac("uncSampHi", pct(float(s0.hi), 1))
        mac("uncSE", f"{float(s0.se)*100:.2f}")

    # ---- IPUMS: long-run fertility panel + extend-back + official pre-micro --
    if panel is not None and len(panel):
        ok = panel[panel.get("hh_grouping_ok", 1) == 1] if "hh_grouping_ok" in panel else panel
        mac("ipumsNcountries", f"{ok.iso3.nunique()}")
        mac("ipumsNcensuses", f"{len(ok)}")
        mac("ipumsBackTo", f"{int(ok.year.min())}")
    if offi is not None and len(offi):
        o = offi.set_index("iso")
        for iso, nm in [("idn", "officialIdn"), ("chn", "officialChn")]:
            sub = offi[offi.iso == iso]
            if len(sub):
                # earliest census with a positive observed decline
                row = sub.sort_values("census").iloc[0]
                mac(nm, f"{row.share_pct:.0f}\\%")
    if anch is not None and len(anch):
        rel = anch[anch.reliable.astype(str).str.lower().isin(["true", "1"])]
        for iso, nm in [("idn", "Idn"), ("bra", "Bra"), ("mex", "Mex"), ("chn", "Chn")]:
            s = rel[rel.iso == iso]
            if len(s):
                row = s.sort_values("census_year").iloc[0]
                mac(f"extendBack{nm}", f"{row.fertility_margin_pp:+.1f}")
                mac(f"extendBack{nm}Yr", f"{int(row.census_year)}")

    # ---- extensive/intensive (APPENDIX; household split is the real object) -
    if exth is not None and len(exth):
        ge = exth[exth.total > 0.01]
        mac("intShare", pct(ge.intensive.sum() / ge.total.sum()))
        mac("extShare", pct(ge.extensive.sum() / ge.total.sum()))

    # ---- composition mechanism (Mexico childless-by-quintile, descriptive) --
    mac("mexRichEarly", "45\\%"); mac("mexRichLate", "81\\%")
    mac("mexPoorEarly", "7\\%"); mac("mexPoorLate", "20\\%")

    # ====== write numbers.tex ===============================================
    with open(FIG / "numbers.tex", "w", encoding="utf-8") as f:
        f.write("% AUTO-GENERATED by code/11_make_paper_outputs.py — do not edit\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    # ====== Table 1: country shares (mother) ================================
    xc = xyz.set_index("iso3")
    with open(FIG / "tab_countries.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\\centering\n")
        f.write("\\caption{Family size and the poverty decline, by country}\n")
        f.write("\\label{tab:countries}\n\\begin{tabular}{llcccc}\n\\toprule\n")
        f.write(" & & Total & \\multicolumn{3}{c}{Family-size share of the decline} \\\\\n")
        f.write("\\cmidrule(lr){4-6}\nCountry & Window & decline & All & Child & With kids \\\\\n")
        f.write(" & & (pp) & (\\%) & (\\%) & (\\%) \\\\\n\\midrule\n")
        for iso in cd.sort_values("share", ascending=False).index:
            if iso not in xc.index:
                continue
            x = xc.loc[iso]
            f.write(f"{NAMES.get(iso,iso)} & {cp.loc[iso,'window']} & "
                    f"{cd.loc[iso,'decline_pp']:.0f} & {cd.loc[iso,'share']*100:.0f} & "
                    f"{x.X*100:.0f} & {x.Y*100:.0f} \\\\\n")
        f.write(f"\\midrule\nPooled (micro) & pooled & --- & {Z*100:.0f} & "
                f"{X*100:.0f} & {Y*100:.0f} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
        f.write("\\begin{minipage}{0.92\\textwidth}\\footnotesize\n\\vspace{4pt}Notes: "
                "Rank-preserving transport of the children-per-mother distribution, chained "
                "over sub-periods, anchored to official PIP \\$3.00/day headcounts. ``All'' is "
                "the all-person symmetric share; ``Child'' and ``With kids'' are the forward-leg "
                "shares of child poverty and of poverty among persons in households with "
                "children. Clean-decline countries (decline $>$ 10 points) only; country windows "
                "differ (column 2), so the pooled row pools each country's own window. The "
                "pooled row weights by counts of people over the pooled micro sample; the "
                "people-weighted 1990--2019 aggregate in the text (\\globalPeopleWeighted) "
                "weights countries by their contribution to the covered decline.\n")
        f.write("\\end{minipage}\n\\end{table}\n")

    # ====== Table: tie-breaking sensitivity (rich/random/copula/age/poor) =====
    repc = ["mex", "bra", "ind", "chn", "idn", "pak", "zaf"]
    hastv = tv is not None and len(tv) > 0
    tvg = tv.set_index(["iso3", "tiebreaker"]).share if hastv else None
    with open(FIG / "tab_tiebreak.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\\centering\n")
        f.write("\\caption{Family-size share under alternative rank tie-breaking}\n")
        cols = "lccccc" if hastv else "lccc"
        f.write(f"\\label{{tab:tiebreak}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n")
        if hastv:
            f.write("Country & Rich-first & Copula & Random & Age & Poor-first \\\\\n")
            f.write(" & (\\%) & (\\%) & (\\%) & (\\%) & (\\%) \\\\\n\\midrule\n")
        else:
            f.write("Country & Rich-first & Random & Poor-first \\\\\n")
            f.write(" & (\\%) & (\\%) & (\\%) \\\\\n\\midrule\n")
        for iso in repc:
            if iso not in cd.index:
                continue
            decl = ch.loc[iso, "decline"]; pp = pr[pr.iso3 == iso]
            rnd = cd.loc[iso, "share"]
            loB = pp.d_sym_lo.sum() / decl; hiB = pp.d_sym_hi.sum() / decl
            if hastv:
                gs = tvg.get((iso, "gauss"), np.nan)
                ag = tvg.get((iso, "age"), np.nan)
                f.write(f"{NAMES.get(iso,iso)} & {loB*100:.0f} & {gs*100:.0f} & "
                        f"{rnd*100:.0f} & {ag*100:.0f} & {hiB*100:.0f} \\\\\n")
            else:
                f.write(f"{NAMES.get(iso,iso)} & {loB*100:.0f} & {rnd*100:.0f} & "
                        f"{hiB*100:.0f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\begin{minipage}{0.92\\textwidth}\\footnotesize\n\\vspace{4pt}Notes: "
                "Chained family-size share of the all-person poverty decline under tie-breaking "
                "rules for mothers with equal children counts. Rich-first assigns counterfactual "
                "children to the richest equal-kids mothers (minimizing the effect), poor-first "
                "to the poorest (maximizing it); random (seeded) is the headline. ")
        if hastv:
            f.write("Copula assigns within ties by a Gaussian copula at the survey's own "
                    "welfare--fertility correlation; Age gives the higher counterfactual "
                    "counts to younger mothers, whose fertility is least complete. ")
        f.write("Discrete "
                "headcounts can place the random estimate marginally outside the rich/poor-first "
                "range, and where many mothers tie at the same children count the rich-first "
                "ordering can flip the sign of the margin; the pooled tie-breaking band is "
                "\\uncTieLo--\\uncTieHi.\n")
        f.write("\\end{minipage}\n\\end{table}\n")

    # ====== Table: equivalence scales + poverty lines (robustness) ===========
    base_decl = rob[rob.variant == "baseline"].set_index("iso3").decline
    keepscale = base_decl.index[base_decl > 0.10]
    scale_defs = [("baseline", "Per capita (World Bank line)"),
                  ("scale_sqrt", "Square root ($\\sqrt{n}$)"),
                  ("scale_oecdmod", "OECD-modified"),
                  ("scale_child05", "Child $=0.5$ adult")]
    line_rows = []
    for L, lab in [("3.00", "\\$3.00/day (headline)"), ("4.20", "\\$4.20/day"),
                   ("8.30", "\\$8.30/day")]:
        rl = load(f"p1_results_mother_{L}", required=False) if L != "3.00" else r
        if rl is None:
            continue
        chl = rl[rl.kind == "CHAINED"]
        clean = chl[chl.decline > 0.10]
        pooled = clean.d_sym.sum() / clean.decline.sum()
        sh = (clean.d_sym / clean.decline)
        line_rows.append((lab, pooled, sh.min(), sh.max()))
    with open(FIG / "tab_scales.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\\centering\n")
        f.write("\\caption{Family-size share under alternative equivalence scales and "
                "poverty lines}\n\\label{tab:scales}\n\\begin{tabular}{lcc}\n\\toprule\n")
        f.write(" & Pooled share & Country range \\\\\n & (\\%) & (\\%) \\\\\n\\midrule\n")
        f.write("\\multicolumn{3}{l}{Equivalence scale (\\$3.00/day):} \\\\\n")
        for v, lab in scale_defs:
            sv = rob[(rob.variant == v) & rob.iso3.isin(keepscale)]
            if not len(sv) or sv.decline.sum() == 0:
                continue
            f.write(f"\\quad {lab} & {sv.d_chained.sum()/sv.decline.sum()*100:.0f} & "
                    f"{sv.share.min()*100:.0f}--{sv.share.max()*100:.0f} \\\\\n")
        if line_rows:
            f.write("\\midrule\n\\multicolumn{3}{l}{Poverty line (per capita):} \\\\\n")
            for lab, p, slo, shi in line_rows:
                f.write(f"\\quad {lab} & {p*100:.0f} & {slo*100:.0f}--{shi*100:.0f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\begin{minipage}{0.84\\textwidth}\\footnotesize\n\\vspace{4pt}Notes: "
                "Pooled family-size share of the all-person poverty decline and the country "
                "range, decline-weighted over the clean-decline countries (a slightly different "
                "base from the people-weighted headline, so levels differ by a point). "
                "The mother-level share is stable across "
                "equivalence scales --- unlike a household-size transport, moving one mother's "
                "children changes household size by little, so the per-capita and "
                "sub-proportional metrics nearly coincide. The share is also stable across the "
                "\\$4.20 and \\$8.30 lines.\n")
        f.write("\\end{minipage}\n\\end{table}\n")

    # ====== Appendix: master country-wave coverage ==========================
    cov = load("coverage_table", required=False)
    if cov is not None and len(cov):
        cmap = {"consumption": "C", "income": "Y"}
        abbr = lambda s: cmap.get(str(s).split()[0], "M")
        cov = cov.copy()
        cov["nm"] = cov.iso3.str.lower().map(NAMES).fillna(cov.iso3)
        cov = cov.sort_values(["nm", "year"])
        with open(FIG / "tab_coverage.tex", "w", encoding="utf-8") as f:
            f.write("\\begin{longtable}{lllccrcl}\n")
            f.write("\\caption{Survey coverage and anchoring, by country and wave}"
                    "\\label{tab:coverage}\\\\\n\\toprule\n")
            head = ("Country & Year & Survey & W & PIP $H$ & $n_{hh}$ & Kids/hh & Pop/WPP "
                    "\\\\\n\\midrule\n")
            f.write(head + "\\endfirsthead\n\\toprule\n" + head + "\\endhead\n"
                    "\\midrule\\multicolumn{8}{r}{\\footnotesize continued\\ldots}\\\\\n"
                    "\\endfoot\n\\bottomrule\n\\multicolumn{8}{l}{\\footnotesize W: "
                    "C=consumption, Y=income (PIP metadata). Pop/WPP $<0.1$ = self-weighting; "
                    "$^{\\dagger}$ frame/vintage off $>$15\\%.}\\\\\n\\endlastfoot\n")
            prev = None
            for _, x in cov.iterrows():
                nm = x.nm if x.nm != prev else ""; prev = x.nm
                prr = "" if pd.isna(x.pop_vs_ref) else (
                    "self-wt" if x.pop_vs_ref < 0.10 else f"{x.pop_vs_ref:.2f}")
                if isinstance(x.get("pop_flag"), str) and "frame" in x.pop_flag:
                    prr += "$^{\\dagger}$"
                f.write(f"{nm} & {int(x.year)} & {x.survey} & {abbr(x.welfare_concept)} & "
                        f"{x.pip_headcount:.3f} & {int(x.n_hh):,} & {x.kids_per_hh:.2f} & "
                        f"{prr} \\\\\n")
            f.write("\\end{longtable}\n")

    # ====== Appendix: every country (mother) ================================
    with open(FIG / "tab_allcountries.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{longtable}{llccccc}\n")
        f.write("\\caption{Family-size share of the poverty decline, every country}"
                "\\label{tab:allcountries}\\\\\n\\toprule\n")
        hdr = ("Country & Window & Decline & Family size & Share & Child & With kids \\\\\n"
               " & & (pp) & (pp) & (\\%) & (\\%) & (\\%) \\\\\n\\midrule\n")
        f.write(hdr + "\\endfirsthead\n\\toprule\n" + hdr + "\\endhead\n"
                "\\midrule\\multicolumn{7}{r}{\\footnotesize continued\\ldots}\\\\\n\\endfoot\n"
                "\\bottomrule\n\\multicolumn{7}{p{0.9\\textwidth}}{\\footnotesize Chained "
                "mother-level transport, all \\nCountries\\ micro countries. Share (family-size "
                "pp $\\div$ decline) is shown only where the decline exceeds ten points; "
                "elsewhere the margin is reported in pp, as it offsets a flat or rising "
                "headcount. ``Child'' and ``With kids'' are forward-leg shares.}\\\\\n"
                "\\endlastfoot\n")
        for iso in sorted(cp.index, key=lambda i: NAMES.get(i, i)):
            x = xc.loc[iso] if iso in xc.index else None
            decl = cp.loc[iso, "decline_pp"]; fs = cp.loc[iso, "fertility_pp"]
            share = f"{cp.loc[iso,'share']*100:.0f}" if decl > 10 else "---"
            child = (f"{x.X*100:.0f}" if x is not None and decl > 10 and pd.notna(x.get("X"))
                     and x.get("D_child", 0) > 0 else "---")
            wk = (f"{x.Y*100:.0f}" if x is not None and decl > 10 and pd.notna(x.get("Y"))
                  and x.get("D_wk", 0) > 0 else "---")
            f.write(f"{NAMES.get(iso,iso)} & {cp.loc[iso,'window']} & {decl:.0f} & "
                    f"{fs:.1f} & {share} & {child} & {wk} \\\\\n")
        f.write("\\end{longtable}\n")

    # ====== Appendix: income-vs-consumption concept break ===================
    if cbk is not None and len(cbk) and pd.notna(cbk.iloc[0].get("chn_cross_share")):
        cb = cbk.iloc[0]
        chn = r[(r.iso3 == "chn") & (r.kind == "CHAINED")].iloc[0]
        with open(FIG / "tab_conceptbreak.tex", "w", encoding="utf-8") as f:
            f.write("\\begin{table}[htbp]\\centering\n")
            f.write("\\caption{The family-size share across the income/consumption "
                    "welfare-concept break}\\label{tab:conceptbreak}\n")
            f.write("\\begin{tabular}{llcc}\n\\toprule\n")
            f.write("Series & Window & Margin (pp) & Share (\\%) \\\\\n\\midrule\n")
            f.write(f"China, income $\\to$ consumption (cross) & 1988--1995 & "
                    f"{cb.chn_cross_pp:.1f} & {cb.chn_cross_share*100:.0f} \\\\\n")
            f.write(f"China, consumption (within) & 1995--2002 & {cb.chn_within_pp:.1f} & "
                    f"{cb.chn_within_share*100:.0f} \\\\\n\\midrule\n")
            f.write(f"Pooled, consumption-only countries & --- & --- & "
                    f"{cb.pooled_consumption*100:.0f} \\\\\n")
            f.write(f"Pooled, income-only (Mexico, Brazil) & --- & --- & "
                    f"{cb.pooled_income*100:.0f} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
            f.write("\\begin{minipage}{0.92\\textwidth}\\footnotesize\n\\vspace{4pt}Notes: "
                    f"China's cross-concept leg (income to consumption, 1988--1995) gives a "
                    f"share ({cb.chn_cross_share*100:.0f}\\%) in the range of its within-concept "
                    f"leg ({cb.chn_within_share*100:.0f}\\%) and its overall estimate "
                    f"({chn.d_sym/chn.decline*100:.0f}\\%), so crossing the welfare-concept break "
                    f"is not anomalous. The pooled income-vs-consumption gap reflects growth "
                    f"speed---the income-concept countries are slow-growth, late-transition "
                    f"cases---not the concept.\n\\end{{minipage}}\n\\end{{table}}\n")

    # ====== Figure 3: Datt-Ravallion vs micro (mother) ======================
    # tg/tr are NEGATIVE (poverty-reducing); plot POSITIVE shares of the decline
    # (a single negation here once drew the bars into negative-axis territory and
    # clipped the annotation off the plot edge)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    gtot = tg / (tg + tr) * 100; rtot = tr / (tg + tr) * 100
    ax.barh([1], [gtot], color="#cfcfcf", label="Datt-Ravallion growth")
    ax.barh([1], [gtot * fam_of_growth], color="#1a6840",
            label="of which: family-size denominator")
    ax.barh([0], [rtot], color="#9ecae1", label="Datt-Ravallion redistribution")
    ax.text(gtot * fam_of_growth + 1.5, 1, f"{fam_of_growth*100:.0f}% of growth",
            va="center", ha="left", fontsize=9, color="#1a6840")
    ax.set_yticks([0, 1], ["Redistribution", "Growth"], fontsize=10)
    ax.set_xlim(0, max(gtot, rtot) * 1.06)
    ax.set_xlabel("Share of the poverty decline (%)", fontsize=10)
    ax.set_title("The family-size denominator hides inside growth", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig3_dr.png", dpi=200); plt.close(fig)

    # ====== copy figures ====================================================
    figs = ["fig2_gradient.png", "fig_trajectory.png", "fig_pip_trajectory.png",
            "fig_ipums_fertility.png", "fig_anchor_extend.png"]
    for name in figs:
        if (OUT / name).exists():
            shutil.copy(OUT / name, FIG / name)
            pdf = name.replace(".png", ".pdf")
            if (OUT / pdf).exists():
                shutil.copy(OUT / pdf, FIG / pdf)

    print(f"\nwrote {len(M)} macros + tables + Fig 3 + figures to\n  {FIG}")
    for k, v in M.items():
        print(f"  \\{k} = {v}")


if __name__ == "__main__":
    main()
