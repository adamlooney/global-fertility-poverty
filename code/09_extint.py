"""09_extint.py — extensive vs intensive fertility margin (Fig 4 replacement).

Splits the family-size poverty effect into:
  EXTENSIVE (0<->1): the first/last child — households crossing the childless
    boundary as fertility falls.
  INTENSIVE (count | >=1): the 2nd, 3rd, ... child among households that keep
    at least one.

Decomposition is at the HOUSEHOLD level via a single coherent intermediate
(reduce counts to the 0/1 boundary, then cross) so it is order-invariant and
telescopes exactly — no Shapley needed (a 3-kid household has no "extensive-
first" path). Forward leg, childless held fixed, chained over sub-periods.

CAVEAT (audit): at the household level "childless" mixes never-parents with
empty-nesters; the clean woman-level version (age at first birth, fraction of
women 30-34 childless) is the separate DHS/IPUMS task. This survey-level split
attributes the poverty effect of the 0/1 transition, whatever its life-cycle
source.

Outputs: out/extint_by_country.csv + out/fig4_extint.png/.pdf
"""

import importlib.util as _ilu
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_sp = _ilu.spec_from_file_location("transport", str(_here / "02_transport.py"))
transport = _ilu.module_from_spec(_sp); _sp.loader.exec_module(transport)
_sp3 = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
runner = _ilu.module_from_spec(_sp3); _sp3.loader.exec_module(runner)

LINE = runner.LINE
OUT = _here.parent / "out"

NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India",
         "pak": "Pakistan", "idn": "Indonesia", "chn": "China",
         "phl": "Philippines", "zaf": "South Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi",
         "civ": "Côte d'Ivoire", "bfa": "Burkina Faso", "mli": "Mali",
         "ner": "Niger", "sen": "Senegal"}


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:
            continue
        w = cfg["waves"]
        ext = inten = tot = 0.0
        for y0, y1 in zip(w[:-1], w[1:]):
            f = transport.transport_pair(anch[y0], anch[y1], LINE, margin="kids",
                                         hold_childless=True)
            ext += f["d_extensive"]
            inten += f["d_intensive"]
            tot += f["H_base"] - f["H_cf"]
        rows.append({"iso3": iso, "y0": w[0], "y1": w[-1],
                     "extensive": ext, "intensive": inten, "total": tot,
                     "addcheck": (ext + inten) - tot})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "extint_by_country.csv", index=False)

    maxerr = df.addcheck.abs().max()
    print(f"[check] extensive+intensive = total, max abs error: {maxerr*100:.5f}pp")
    print("\n=== extensive vs intensive (chained, pp; share of kids margin) ===")
    show = df[df.total > 0.01].sort_values("total", ascending=False)
    print(f"{'iso':4s} {'total':>6s} {'extens':>6s} {'intens':>6s} | "
          f"{'ext%':>5s} {'int%':>5s}")
    for _, x in show.iterrows():
        e, i = x.extensive / x.total * 100, x.intensive / x.total * 100
        print(f"{x.iso3:4s} {x.total*100:6.2f} {x.extensive*100:6.2f} "
              f"{x.intensive*100:6.2f} | {e:4.0f}% {i:4.0f}%")
    g = df[df.total > 0.01]
    print(f"\npooled (positive-margin countries): extensive "
          f"{g.extensive.sum()/g.total.sum()*100:.0f}% / intensive "
          f"{g.intensive.sum()/g.total.sum()*100:.0f}% of the family-size effect")

    # Figure 4: stacked extensive + intensive per country
    p = df[df.iso3.isin(NAMES)].copy()
    p["label"] = p.iso3.map(NAMES)
    p = p[p.total > 0.005].sort_values("total")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    y = range(len(p))
    ax.barh(y, p.intensive * 100, height=0.62, color="#1a6840", zorder=3,
            label="Intensive (2nd, 3rd, … child)")
    ax.barh(y, p.extensive * 100, left=p.intensive * 100, height=0.62,
            color="#9ecae1", zorder=3,
            label="Extensive (first/last child, 0↔1)")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(list(y), p.label, fontsize=9)
    ax.set_xlabel("Contribution to the poverty decline (percentage points)",
                  fontsize=10)
    ax.set_title("Fertility's poverty effect: mostly the INTENSIVE margin\n"
                 "(fewer 2nd/3rd children), with a smaller first-birth (0↔1) part",
                 fontsize=12, loc="left")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    fig.tight_layout()
    for ext_ in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_extint.{ext_}", dpi=200)
    print("saved out/extint_by_country.csv, out/fig4_extint.png/.pdf")


if __name__ == "__main__":
    main()
