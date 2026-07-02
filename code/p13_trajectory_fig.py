"""p13_trajectory_fig.py — ONE chart, all countries: the cumulative contribution of
falling fertility to the $3/day poverty rate over time, indexed to 0 in 2000 (common
support; interpolated). Solid between survey waves (real consumption data); dashed where
the line is projected back/forward with IPUMS census fertility (reliable countries only).

Per country the curve is the running sum of the mother-level fertility margins:
  survey->survey: decompose_pair d_all (symmetric).
  census node (pre-first / post-last wave): the anchor transport margin (02c), so the
  line extends to the 1960s-70s where census fertility exists.
Rising = cumulative poverty reduction delivered by smaller families.
"""
import importlib.util as _ilu
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
def _load(n, p):
    s = _ilu.spec_from_file_location(n, str(_here / p)); m = _ilu.module_from_spec(s)
    s.loader.exec_module(m); return m
M = _load("m02b", "02b_transport_mother.py")
C = _load("m02c", "02c_transport_anchor.py")
ROOT = _here.parent
OUT = ROOT / "out"
SEED = 12345

PANEL = pd.read_csv(OUT / "ipums_fertility_panel.csv"); PANEL["iso"] = PANEL.iso3.str.lower()
ANCH = pd.read_csv(OUT / "ipums_anchor_results.csv")
RELIABLE = set(ANCH[ANCH.reliable].iso.unique()) if "reliable" in ANCH else set()
NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India", "pak": "Pakistan",
         "idn": "Indonesia", "chn": "China", "zaf": "S. Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi", "civ": "Côte d'Ivoire",
         "bfa": "Burkina Faso", "mli": "Mali", "ner": "Niger", "sen": "Senegal", "egy": "Egypt"}
HILITE = {"ind": "#d62728", "chn": "#1f77b4", "idn": "#2ca02c", "bra": "#ff7f0e",
          "mex": "#9467bd", "pak": "#8c564b"}


def census_pre(iso, before):
    s = PANEL[(PANEL.iso == iso) & (PANEL.hh_grouping_ok == 1)
             & (PANEL.exact_link_rate > 0.6) & (PANEL.year < before)]
    return sorted(s.year.astype(int))


def country_curve(iso):
    """nodes: list of (year, cumF_pp, is_survey). cumF = running sum of fertility margins."""
    waves = sorted(M.RUN.COUNTRIES[iso]["waves"])
    rng = np.random.default_rng(SEED)
    F = {waves[0]: 0.0}
    for a, b in zip(waves[:-1], waves[1:]):
        try:
            m = M.decompose_pair(iso, a, b, 3.00, "PROB", rng)["d_all"] * 100
        except Exception:
            m = np.nan
        F[b] = F[a] + (m if m == m else 0.0)
    surv = set(waves)
    # census back-projection (reliable only)
    if iso in RELIABLE:
        for B in census_pre(iso, waves[0]):
            try:
                r = C.decompose_anchor(iso, waves[0], B, 3.00, "PROB")
            except Exception:
                continue
            F[B] = F[waves[0]] - r["fertility_margin_pp"]
    xs = sorted(F)
    ys = np.array([F[x] for x in xs])
    f2000 = float(np.interp(2000, xs, ys))           # cumulative reduction at 2000
    ys = ys - f2000                                   # fertility reduction since 2000 (pp)
    # actual $3 poverty RATE in 2000 (the level each line is pinned to)
    waves = sorted(M.RUN.COUNTRIES[iso]["waves"])
    pov2000 = float(np.interp(2000, waves, [M.pip_hc(iso, 3.00, w) * 100 for w in waves]))
    # the line is the poverty rate left after fertility's reduction, pinned at 2000:
    #   level(t) = pov2000 - (cumulative fertility reduction from 2000 to t)
    lvl = np.clip(pov2000 - ys, 0, None)
    return [(x, y, x in surv) for x, y in zip(xs, lvl)], pov2000


def main():
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for iso in M.RUN.COUNTRIES:
        try:
            nodes, pov2000 = country_curve(iso)
        except Exception as e:
            print(f"  skip {iso}: {e}"); continue
        if len(nodes) < 2:
            continue
        col = HILITE.get(iso, "#c8c8c8")
        z = 5 if iso in HILITE else 2
        lw = 2.4 if iso in HILITE else 1.0
        for (x0, y0, s0), (x1, y1, s1) in zip(nodes[:-1], nodes[1:]):
            ax.plot([x0, x1], [y0, y1], ls="-" if (s0 and s1) else "--",
                    color=col, lw=lw, zorder=z, alpha=0.95 if iso in HILITE else 0.6)
        xr, yr, _ = nodes[-1]
        if iso in HILITE:
            ax.annotate(f" {NAMES.get(iso, iso)}", (xr, yr), fontsize=9,
                        color=col, va="center", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.axvline(2000, color="#888888", lw=0.8, ls=":")
    ax.annotate("2000 (anchor)", (2000, ax.get_ylim()[1]),
                xytext=(2001, ax.get_ylim()[1] * 0.97), fontsize=8, color="#666666", va="top")
    ax.set_xlabel("Year")
    ax.set_ylabel("$3/day poverty rate attributable to fertility (%)\n(pinned to each "
                  "country's actual 2000 rate; the decline is poverty fertility removed)",
                  fontsize=10)
    ax.set_title("Reduction in $3/day poverty from falling fertility, by country\n"
                 "each line pinned to its 2000 poverty rate — solid = between consumption "
                 "surveys, dashed = IPUMS census projection", fontsize=12, loc="left")
    ax.grid(color="#f0f0f0"); ax.spines[["top", "right"]].set_visible(False)
    ax.plot([], [], "-", color="#888", label="between surveys (data)")
    ax.plot([], [], "--", color="#888", label="IPUMS projection")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"fig_trajectory.{e}", dpi=170)
    print("saved out/fig_trajectory.png/.pdf")


if __name__ == "__main__":
    main()
