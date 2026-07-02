"""p14_pip_trajectory.py — companion to fig_trajectory: the ACTUAL official $3/day
poverty rate (World Bank PIP lined-up), same countries / colors / axes, for side-by-side
comparison. The fertility figure's line is the fertility-only piece; this is the whole
decline. PIP starts 1981, so there is no pre-1981 segment (unlike the census projection).
"""
import importlib.util as _ilu
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
ROOT = _here.parent
EXT = ROOT / "data" / "external" / "pip"

LD = pd.read_csv(EXT / "pip_300_linedup_2026-06-10.csv")
LD = LD[(LD.reporting_level == "national") & (LD.reporting_year <= 2024)]
NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India", "pak": "Pakistan",
         "idn": "Indonesia", "chn": "China", "zaf": "S. Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi", "civ": "Côte d'Ivoire",
         "bfa": "Burkina Faso", "mli": "Mali", "ner": "Niger", "sen": "Senegal", "egy": "Egypt"}
HILITE = {"ind": "#d62728", "chn": "#1f77b4", "idn": "#2ca02c", "bra": "#ff7f0e",
          "mex": "#9467bd", "pak": "#8c564b"}


def main():
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for iso in M.RUN.COUNTRIES:
        code = M.RUN.COUNTRIES[iso]["pip"]
        s = (LD[LD.country_code == code].sort_values("welfare_type")
             .drop_duplicates("reporting_year").sort_values("reporting_year"))
        if s.empty:
            continue
        x = s.reporting_year.to_numpy(); y = s.headcount.to_numpy() * 100
        col = HILITE.get(iso, "#c8c8c8")
        z = 5 if iso in HILITE else 2
        lw = 2.4 if iso in HILITE else 1.0
        ax.plot(x, y, "-", color=col, lw=lw, zorder=z,
                alpha=0.95 if iso in HILITE else 0.6)
        if iso in HILITE:
            ax.annotate(f" {NAMES.get(iso, iso)}", (x[-1], y[-1]), fontsize=9,
                        color=col, va="center", fontweight="bold")
    ax.axvline(2000, color="#888888", lw=0.8, ls=":")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Year")
    ax.set_ylabel("$3/day poverty rate (%) — actual, World Bank PIP", fontsize=10)
    ax.set_title("Actual $3/day poverty rate, by country (World Bank PIP)\n"
                 "the whole decline (income + demography) — compare with the "
                 "fertility-only figure", fontsize=12, loc="left")
    ax.grid(color="#f0f0f0"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT_dir := ROOT / "out" / f"fig_pip_trajectory.{e}", dpi=170)
    print("saved out/fig_pip_trajectory.png/.pdf")


if __name__ == "__main__":
    main()
