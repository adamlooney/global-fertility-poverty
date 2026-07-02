"""03_run_phase1.py — Phase 1 pilot: real-microdata transport for Mexico and Peru.

For each country: anchor every harmonized wave to the official PIP headcount at $3.00
(2021 PPP), run the rank-preserving children transport on consecutive wave pairs and on
the endpoint pair, with Manski-style tiebreaker bounds, and report the chained share of
the poverty decline attributable to the family-size margin.

Output: out/p1_results.csv + printed summary & validation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
_t = import_module("02_transport".replace("02_transport","02_transport")) if False else None
# direct import of numeric-prefixed module:
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("transport", str(Path(__file__).resolve().parent / "02_transport.py"))
transport = _ilu.module_from_spec(_spec); _spec.loader.exec_module(transport)
decompose, pip_anchor = transport.decompose, transport.pip_anchor
dr_decompose, sym_bounds = transport.dr_decompose, transport.sym_bounds
manski_sym = transport.manski_sym
dr_family = transport.dr_family
_dummy_import = None  # was: from transport_mod import decompose, pip_anchor  # noqa: E402  (see import shim below)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "out"
LINE = 3.00
# full PIP survey-series pull (172 countries, $3.00 line, version-pinned);
# verified identical to the old 20-country data/clean/pip_survey_series.csv
# on every overlapping row (headcount + reporting_pop)
PIP_SRV = ROOT / "data" / "external" / "pip" / "pip_300_surveyonly_2026-06-10.csv"

COUNTRIES = {
    # 1984/1989/2000 = tradicional DBF waves (added 2026-06-12 per coverage
    # clock — 9.6pp of the under-18-share decline was pre-2008).
    "mex": {"pip": "MEX", "waves": [1984, 1989, 2000, 2008, 2016, 2024],
            "welfare_type": "income"},
    # Peru: ENNIV 1985/1994 (LSMS, consumption — PIP's own 80s-90s rows;
    # no PIP row for ENNIV 1991) + ENAHO 2004+ (income per PIP). The
    # 1994->2004 pair crosses survey AND concept breaks exactly where
    # PIP's own series does — lead within-concept (audit item 2).
    "per": {"pip": "PER", "waves": [1985, 1994, 2004, 2010, 2016, 2023],
            "welfare_type": "mixed (consumption 1985/94; income 2004+)",
            "anchor": {1985: ("consumption", 1985), 1994: ("consumption", 1994),
                       2004: ("income", 2004), 2010: ("income", 2010),
                       2016: ("income", 2016), 2023: ("income", 2023)}},
    # India: NSS 43/50/61/68-T1 + HCES 2022-23. PIP anchors exist for all five.
    # Comparability breaks (URP -> MMRP -> HCES redesign) are absorbed by
    # per-wave PIP anchoring; chained pairs cross the breaks knowingly.
    "ind": {"pip": "IND", "waves": [1987, 1993, 2004, 2011, 2022],
            "welfare_type": "consumption"},
    # Pakistan: HIES = PIP's source survey. 2018->2024 is a poverty INCREASE
    # episode (report pp, not shares). Welfare aggregate is coarse (code-band
    # recall heuristic); anchored ranks carry the analysis.
    # 1991 = PIHS (LSMS; aggregate BUILT in ingest; self-weighting,
    # anchors to PIP 1990 = its source). 1996 = HIES 1996-97 (SPSS PUF;
    # aggregate BUILT in ingest; ships no design weights -> post-stratified
    # to the WB urban share, anchors to PIP 1996). The 1996 PUF under-counts
    # adults (low hh size), so children-per-HOUSEHOLD dips across it; but
    # children-per-MOTHER (the main spec) is monotonic 1991>1996>2004 and the
    # chained 1991->2004 total is preserved.
    "pak": {"pip": "PAK", "waves": [1991, 1996, 2004, 2010, 2015, 2018, 2024],
            "welfare_type": "consumption"},
    # Indonesia: IFLS (13 provinces, ~83% of pop), unweighted, anchored to
    # PIP's SUSENAS national headcounts — representativeness caveat. IFLS2
    # (fielded pre-crisis 1997) anchors to PIP 1996.
    "idn": {"pip": "IDN", "waves": [1993, 1997, 2000, 2007, 2014],
            "welfare_type": "consumption"},
    # China: CHIP rural + urban are separate unweighted samples — anchor
    # each to PIP's own rural/urban headcount and weight cells to PIP
    # reporting_pop. Welfare concept follows PIP: income pre-1990 (CHIP
    # 1988 -> PIP 1987), consumption after (1995 -> 1996, 2002 -> 2002).
    # The 1988->1995 pair crosses the income->consumption break exactly
    # where PIP's own China series does (flagged in memo). Migrant
    # samples excluded (so is PIP's CRHS/CUHS frame).
    "chn": {"pip": "CHN", "waves": [1988, 1995, 2002], "by_cell": True,
            "welfare_type": "mixed (income 1988; consumption 1995/2002)",
            "anchor": {1988: ("income", 1987), 1995: ("consumption", 1996),
                       2002: ("consumption", 2002)}},
    # Brazil: PNAD 1981/1990/2001/2014 + PNADC 2023 visita 1 — PIP anchor
    # rows exist for all five years (income concept throughout). Old-PNAD
    # coverage excludes the rural North (PIP anchors to the same PNAD).
    "bra": {"pip": "BRA", "waves": [1981, 1990, 2001, 2014, 2023],
            "welfare_type": "income"},
    # Nigeria: GHS-Panel W1 2010 (PIP 2010 = GHSP-W1) + NLSS 2018-19
    # (PIP 2018 = LSS) + NLSS 2022-23 (aggregate BUILT in ingest; PIP 2022
    # = its source). Urban-frame break 2018->2022 (35% -> 62%, new NBS
    # frame) — flag the pair. GHS-W5 2023 stays deferred.
    "nga": {"pip": "NGA", "waves": [2010, 2018, 2022],
            "welfare_type": "consumption"},
    # Ethiopia: SHIP/HICES 1999-2000 + 2004-05 (PIP's source survey), then
    # ESS3 2015-16 and ESS5 2021-22 anchored to PIP 2015 (HICES) / 2021
    # (HCES) — different survey, same year; IFLS-style mismatch caveat.
    "eth": {"pip": "ETH", "waves": [1999, 2004, 2015, 2021],
            "welfare_type": "consumption"},
    # WAEMU EHCVM (PIP's source; anchors at 2018 + 2021 for all five).
    # Sahel contrast group: fertility NOT yet falling in BFA/MLI — expect
    # small/negative kids margins over this short span.
    "bfa": {"pip": "BFA", "waves": [2018, 2021], "welfare_type": "consumption"},
    # CIV: CILSS 1985-87 (first LSMS; constructed hhexp aggregates;
    # relative weights) + EHCVM 2018/2021. The 1987->2018 pair spans 31
    # years — PRESENT AS TWO EPISODES in the paper, not one chain.
    "civ": {"pip": "CIV", "waves": [1985, 1986, 1987, 2018, 2021],
            "welfare_type": "consumption"},
    "mli": {"pip": "MLI", "waves": [2018, 2021], "welfare_type": "consumption"},
    "ner": {"pip": "NER", "waves": [2018, 2021], "welfare_type": "consumption"},
    "sen": {"pip": "SEN", "waves": [2018, 2021], "welfare_type": "consumption"},
    # Philippines FIES: household-level only; kids margin = members UNDER
    # 15 (age-band counts; no roster — flag in pooled tables). 7 waves
    # 1985-2009; 2003 skipped (PUF has no urban var); PUFs after 2009
    # have no age info at all -> post-2009 stays model-layer.
    "phl": {"pip": "PHL", "waves": [1985, 1988, 1991, 1994, 1997, 2000, 2009],
            "welfare_type": "consumption"},
    # East Africa NADA batch (all = PIP's source surveys; exact anchor
    # years except TZA 2017-18 -> PIP 2018 via nearest).
    # KEN WMS 1992/1994/1997 (PIP's own 90s sources; 1992 aggregate BUILT).
    # Kenya is nonmonotonic: ~32% (90s) -> 44.6% (2005) -> 37.7% (2015).
    # WMS roster definitions wobble across waves (kids/hh 2.55 / 2.91 /
    # 2.38 — 1994 includes absent members): paper reports the 90s with a
    # membership-definition caveat + no-1990s sensitivity chain.
    "ken": {"pip": "KEN", "waves": [1992, 1994, 1997, 2005, 2015],
            "welfare_type": "consumption"},
    # GHA 1991 = SHIP-harmonized GLSS3 (self-weighting sample, WTA_HH==1).
    "gha": {"pip": "GHA", "waves": [1991, 2005, 2016],
            "welfare_type": "consumption"},
    # RWA 2000 = EICV1 aggregate BUILT in ingest (Spearman .905 vs official
    # quintile; urban=milieu==1 runs low vs census — cell flag in memo).
    "rwa": {"pip": "RWA", "waves": [2000, 2016, 2023],
            "welfare_type": "consumption"},
    "tza": {"pip": "TZA", "waves": [2011, 2017], "welfare_type": "consumption"},
    # South Africa: PSLSD 1993 (PIP's 1993 source) + IES 2010-11 (PIP 2010).
    # LCS 2014-15 deferred — persons file not on disk (manual-steps §10).
    # PSLSD weighted pop -8% vs WPP (weight vintage; documented in ingest).
    # 2014 (LCS persons file) + 2022 (IES + geography zip) added in
    # backfill batch 3. IES-2022 weights gross +10% vs PIP pop (flag).
    "zaf": {"pip": "ZAF", "waves": [1993, 2010, 2014, 2022],
            "welfare_type": "consumption"},
    # Uganda UNPS panel: small n (~2.5-3k hh), weights gross 13-29% under
    # WPP (panel vintage; 2009 pov file has 2010/11-vintage ids -> 85%
    # match) — representativeness flag; anchoring fixes levels. 2005-06
    # baseline lacks a consumption aggregate on disk (manual-steps §10).
    "uga": {"pip": "UGA", "waves": [2009, 2019], "welfare_type": "consumption"},
    # Malawi IHS2 2004 + IHS5 2019: stalled-transition case (kids/hh
    # 2.36 -> 2.27); poverty ROSE 74.4 -> 75.4 — report pp, not shares.
    "mwi": {"pip": "MWI", "waves": [2004, 2019], "welfare_type": "consumption"},
    # Egypt: ERF/OAMDI Harmonized HIECS (CAPMAS), all 9 waves. Welfare = totexp =
    # ANNUAL household total expenditure, nominal LCU (ERF convention; no deflator),
    # per-wave PIP-anchored. (`pcexp` in the HH file is PERSONAL-CARE expenditure, a
    # ~2-3% category -- NOT per capita; do not use it.) totexp/size rises every wave
    # and PIP real means track Egyptian inflation, so the data is comparable.
    # NOTE: Egypt has genuinely LOW extreme ($3) poverty every wave (0-4%); 1999
    # ~0% is a real late-1990s-boom low, not an artifact -> $3 is a low-information
    # line for Egypt. Real decline is at $4.20/$8.30. Endpoint matters (1999 boom
    # low): $4.20 share is ~20% from 2004, larger from the 1999 cyclical trough.
    "egy": {"pip": "EGY", "waves": [1999, 2004, 2008, 2010, 2012, 2015, 2017,
                                    2019, 2021], "welfare_type": "consumption"},
}


def pip_headcounts(iso3: str, welfare_type: str) -> dict:
    srv = pd.read_csv(PIP_SRV)
    srv = srv[(srv.country_code == iso3) & (srv.reporting_level == "national")
              & (srv.welfare_type == welfare_type)]
    return dict(zip(srv.reporting_year.astype(int), srv.headcount))


def nearest_headcount(hc: dict, year: int):
    if year in hc:
        return hc[year], year
    cand = min(hc, key=lambda y: abs(y - year))
    return hc[cand], cand


def pip_cell_anchor(iso3: str, welfare_type: str, year: int, level: str):
    """PIP headcount + reporting_pop for one reporting level (rural/urban)."""
    srv = pd.read_csv(PIP_SRV)
    r = srv[(srv.country_code == iso3) & (srv.reporting_level == level)
            & (srv.welfare_type == welfare_type)
            & (srv.reporting_year == year)]
    assert len(r) == 1, f"PIP {iso3} {level} {welfare_type} {year}: {len(r)} rows"
    return float(r.headcount.iloc[0]), float(r.reporting_pop.iloc[0])


def anchor_by_cell(df, cfg, yr, line, es=None, quiet=False):
    """Anchor rural/urban subsamples separately (CHIP-style separate samples
    with no weights); weight each cell so person totals match PIP pops."""
    wtype, pyr = cfg["anchor"][yr]
    parts = []
    for level, u in [("rural", 0), ("urban", 1)]:
        sub = df[df.urban == u].copy()
        H, pop = pip_cell_anchor(cfg["pip"], wtype, pyr, level)
        sub, _ = pip_anchor(sub, H, line, es=es)
        sub["weight"] = pop / sub.n_members.sum()
        parts.append(sub)
        if not quiet:
            print(f"  {yr} {level}: anchored to PIP {pyr} H={H:.3f} ({wtype}); "
                  f"pop {pop/1e6:.0f}M, {len(sub):,} hh")
    return pd.concat(parts, ignore_index=True)


def load_anchored(iso, cfg, line=LINE, es=None, quiet=False, collect=None):
    """Read each harmonized wave and anchor it to PIP (per-cell for by_cell
    countries). Returns {year: anchored df}. es passes an equivalence scale
    through to pip_anchor (robustness variants). If `collect` is a list, append
    one per-wave coverage dict to it (point-4 master coverage table); default
    None leaves behavior byte-identical for every other caller."""
    per_wave = (not cfg.get("by_cell")) and ("anchor" in cfg)
    hc = None if (cfg.get("by_cell") or per_wave) else \
        pip_headcounts(cfg["pip"], cfg["welfare_type"])
    anchored = {}
    for yr in cfg["waves"]:
        df = pd.read_parquet(CLEAN / f"hh_{iso}_{yr}.parquet")
        if cfg.get("by_cell"):
            df = anchor_by_cell(df, cfg, yr, line, es=es, quiet=quiet)
            concept, used, scale = cfg["anchor"][yr][0], cfg["anchor"][yr][1], np.nan
            H = float((df.weight * df.n_members * (df.welfare_pc < line)).sum()
                      / (df.weight * df.n_members).sum())
            if not quiet:
                print(f"    {yr} kids/hh="
                      f"{np.average(df.n_kids, weights=df.weight):.2f}")
        else:
            if per_wave:
                # national anchoring with per-wave welfare concept + PIP year
                wtype, pyr = cfg["anchor"][yr]
                H, used = nearest_headcount(pip_headcounts(cfg["pip"], wtype),
                                            pyr)
                concept = wtype
            else:
                H, used = nearest_headcount(hc, yr)
                concept = cfg["welfare_type"]
            df, scale = pip_anchor(df, H, line, es=es)
            if not quiet:
                flag = "" if used == yr else f"  [PIP year {used} used]"
                print(f"  {yr}: anchored to PIP H={H:.3f}{flag}; kids/hh="
                      f"{np.average(df.n_kids, weights=df.weight):.2f}")
        if collect is not None:
            pw = (df.weight * df.n_members)
            pop = float(pw.sum())
            kids = float((df.weight * df.n_kids).sum())
            # anchor QUALITY = how closely the anchored headcount reproduces the
            # official PIP figure (the units-conversion `scale` is mechanically
            # far from 1 for native-currency welfare and is NOT itself a flag).
            # A miss means a mass point sits at the poverty cut.
            h_ach = float((pw * (df.welfare_pc < line)).sum() / pop)
            collect.append({
                "iso3": iso, "year": yr, "pip_year": used,
                "welfare_concept": concept, "pip_headcount": H,
                "anchor_factor": scale, "anchor_match": abs(h_ach - H),
                "anchor_flag": "ANCHOR MISS" if abs(h_ach - H) > 0.005 else "",
                "n_hh": int(len(df)), "survey_pop": pop, "survey_children": kids,
                "kids_per_hh": float(np.average(df.n_kids, weights=df.weight)),
                "urban_share": float((df.weight * df.urban).sum() / df.weight.sum()),
                "by_cell": bool(cfg.get("by_cell", False)),
            })
        anchored[yr] = df
    return anchored


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []
    for iso, cfg in COUNTRIES.items():
        print(f"\n===== {iso.upper()} (PIP welfare: {cfg['welfare_type']}) =====")
        anchored = load_anchored(iso, cfg, LINE)
        pairs = list(zip(cfg["waves"][:-1], cfg["waves"][1:]))
        if len(cfg["waves"]) > 2:
            pairs.append((cfg["waves"][0], cfg["waves"][-1]))
        for y0, y1 in pairs:
            res = decompose(anchored[y0], anchored[y1], LINE)
            bnd = sym_bounds(anchored[y0], anchored[y1], LINE)
            mr = manski_sym(anchored[y0], anchored[y1], LINE, "rank")
            mf = manski_sym(anchored[y0], anchored[y1], LINE, "full")
            dr = dr_decompose(anchored[y0], anchored[y1], LINE)
            drf = dr_family(anchored[y0], anchored[y1], LINE)
            tag = ("ENDPOINTS" if (y0, y1) == (cfg["waves"][0], cfg["waves"][-1])
                   and len(cfg["waves"]) > 2 else "pair")
            rows.append({"iso3": iso, "pair": f"{y0}-{y1}", "kind": tag, **res, **dr,
                         **drf,
                         "d_sym_lo": bnd["d_sym_lo"], "d_sym_hi": bnd["d_sym_hi"],
                         **mr, **mf,
                         "share_lo": bnd["d_sym_lo"] / res["decline"] if res["decline"] else np.nan,
                         "share_hi": bnd["d_sym_hi"] / res["decline"] if res["decline"] else np.nan})
            print(f"  {y0}->{y1} [{tag}]: H {res['H0']:.3f}->{res['H1']:.3f} "
                  f"(decline {res['decline']*100:.1f}pp) | kids-margin sym "
                  f"{res['d_sym']*100:.2f}pp = {res['share_sym']*100:.0f}% of decline "
                  f"[bounds {bnd['d_sym_lo']*100:.2f}, {bnd['d_sym_hi']*100:.2f}] | "
                  f"within {res['d_within_fwd']*100:.2f} comp {res['d_comp_fwd']*100:.2f} | "
                  f"DR growth {dr['dr_growth']*100:+.1f} redist {dr['dr_redist']*100:+.1f} "
                  f"(reclass {drf['reclassified_growth']*100:+.2f}pp vs d_sym "
                  f"{res['d_sym']*100:+.2f}pp) | "
                  f"cf-kids-vs-target {res['verify_kids_cf_vs_target']:+.4f}")
            print(f"      manski rank-preserving [{mr['rank_lo']*100:.2f}, "
                  f"{mr['rank_hi']*100:.2f}]  full [{mf['full_lo']*100:.2f}, "
                  f"{mf['full_hi']*100:.2f}]")
        # chained = sum of consecutive-pair symmetric effects
        cons = [r for r in rows if r["iso3"] == iso and r["kind"] == "pair"]
        chain = sum(r["d_sym"] for r in cons)
        total = cons[0]["H0"] - cons[-1]["H1"]
        print(f"  CHAINED ({cfg['waves'][0]}->{cfg['waves'][-1]}): kids margin "
              f"{chain*100:.2f}pp of {total*100:.1f}pp decline = {chain/total*100:.0f}%")
        rows.append({"iso3": iso, "pair": f"chained", "kind": "CHAINED",
                     "d_sym": chain, "decline": total, "share_sym": chain / total})
    pd.DataFrame(rows).to_csv(OUT / "p1_results.csv", index=False)
    print(f"\nresults -> out/p1_results.csv")


if __name__ == "__main__":
    main()
