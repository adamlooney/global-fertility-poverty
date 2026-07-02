"""23_run_anchor.py — Phase C runner: extend each micro country's fertility
decomposition over its IPUMS census years, anchored on the nearest consumption survey.

Per (country, census year B): anchor A = nearest survey wave (pre-survey -> earliest;
post-survey -> latest); margin = impose census-B fertility on anchor A (02c). Tags
relation (pre/interior/post) + gap; for pre-survey rows also reports a latest-wave
anchor as a copula-drift robustness. Interior rows (gap<=2) double as validation
(margin should be ~0, census kpm ~ survey kpm).

Outputs: out/ipums_anchor_results.csv + out/fig_anchor_extend.png/pdf.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_c = _ilu.spec_from_file_location("m02c", str(_here / "02c_transport_anchor.py"))
C = _ilu.module_from_spec(_c); _c.loader.exec_module(C)
M = C.M
ROOT = _here.parent
OUT = ROOT / "out"

COUNTRIES = ["bfa", "bra", "chn", "egy", "eth", "gha", "idn", "ken", "mex",
             "mli", "mwi", "pak", "per", "rwa", "sen", "tza", "uga", "zaf"]
LINES = [3.00, 4.20]


def pick_anchor(B, waves):
    if B < min(waves):
        return min(waves), "pre"
    if B > max(waves):
        return max(waves), "post"
    return min(waves, key=lambda w: abs(w - B)), "interior"


def main():
    panel = pd.read_csv(OUT / "ipums_fertility_panel.csv")
    panel["iso"] = panel.iso3.str.lower()
    rows = []
    for iso in COUNTRIES:
        waves = M.waves_of(iso)
        cens = panel[(panel.iso == iso) & (panel.hh_grouping_ok == 1)]
        for _, c in cens.sort_values("year").iterrows():
            B = int(c.year)
            A, rel = pick_anchor(B, waves)
            link = float(c.exact_link_rate)
            added = []
            for line in LINES:
                try:
                    r = C.decompose_anchor(iso, A, B, line, "PROB")
                except Exception as e:
                    print(f"  {iso} {B} L{line}: FAIL {e}")
                    continue
                r.update(relation=rel, gap=abs(B - A), link_rate=link)
                if rel == "pre" and max(waves) != A:
                    rL = C.decompose_anchor(iso, max(waves), B, line, "PROB")
                    r["margin_lateanchor_pp"] = rL["fertility_margin_pp"]
                else:
                    r["margin_lateanchor_pp"] = np.nan
                rows.append(r); added.append(r)
            r3 = next((x for x in added if abs(x["line"] - 3.0) < 1e-6), None)
            if r3:
                print(f"  {iso} {B} (anchor {A}, {rel}, gap {abs(B-A)}, link {link*100:.0f}%): "
                      f"$3 margin {r3['fertility_margin_pp']:+.2f}pp | "
                      f"kpm {r3['kpm_census']:.2f}->{r3['kpm_anchor']:.2f}")
    df = pd.DataFrame(rows)

    # ---- per-country comparability / reliability from interior overlaps ----
    d3 = df[df.line == 3.00]
    gapmap = {}
    for iso, g in d3.groupby("iso"):
        intr = g[(g.relation == "interior") & (g.gap <= 3) & (g.kpm_anchor > 0.5)]
        gapmap[iso] = ((intr.kpm_census - intr.kpm_anchor).abs().median()
                       if len(intr) else np.nan)
    df["interior_kpm_gap"] = df.iso.map(gapmap)
    # a row is reliable if its anchor roster is usable AND the country's census-vs-
    # survey kids/mother levels agree at overlaps (comparability of the borrowed marginal)
    df["reliable"] = (df.kpm_anchor > 0.5) & (df.interior_kpm_gap < 0.22)
    df.to_csv(OUT / "ipums_anchor_results.csv", index=False)
    print(f"\nsaved out/ipums_anchor_results.csv ({len(df)} rows)")

    intr = df[(df.line == 3.00) & (df.relation == "interior") & (df.gap <= 2)]
    print(f"\ninterior validation (gap<=2, n={len(intr)}): "
          f"median |margin| {intr.fertility_margin_pp.abs().median():.2f}pp | "
          f"median |kpm gap| {(intr.kpm_census-intr.kpm_anchor).abs().median():.3f}")
    rel_iso = sorted(df[df.reliable].iso.unique())
    unrel = sorted(set(d3.iso) - set(rel_iso))
    print(f"reliable countries ({len(rel_iso)}): {rel_iso}")
    print(f"flagged (comparability/broken anchor): {unrel}")
    print("  per-country interior kids/mother gap (census EXACT vs survey PROB):")
    for iso in sorted(gapmap, key=lambda k: (gapmap[k] if gapmap[k]==gapmap[k] else 9)):
        print(f"    {iso}: {gapmap[iso]:.3f}" if gapmap[iso] == gapmap[iso]
              else f"    {iso}: n/a (no interior overlap)")

    # extend-back figure: longest-reach countries, margin vs census year ($3)
    _figure(df)


def _figure(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d3 = df[df.line == 3.00]
    # the reliable extend-back countries named in the paper (census and survey
    # fertility agree at the overlap); PER/EGY diverge and are left out of the figure.
    show = ["idn", "mex", "bra", "chn"]
    show = [s for s in show if s in d3.iso.values]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), sharex=False)
    for ax, iso in zip(axes.ravel(), show):
        s = d3[d3.iso == iso].sort_values("census_year")
        col = ["#1f77b4" if r == "pre" else "#999999" if r == "interior" else "#d62728"
               for r in s.relation]
        ax.bar(s.census_year, s.fertility_margin_pp, color=col, width=4)
        ax.axhline(0, color="k", lw=0.6)
        anchor = M.waves_of(iso)
        ax.axvspan(min(anchor), max(anchor), color="#f0f0f0", zorder=0)
        ax.set_title(f"{iso.upper()} (survey {min(anchor)}-{max(anchor)})",
                     fontsize=10, loc="left")
        ax.set_ylabel("margin (pp)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Census-based backward extension: poverty at survey-year living "
                 "standards under each census year's fertility ($3.00/day)",
                 fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_anchor_extend.{ext}", dpi=160)
    print("saved out/fig_anchor_extend.png")


if __name__ == "__main__":
    main()
