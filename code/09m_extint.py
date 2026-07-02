"""09m_extint.py — extensive vs intensive fertility margin, MOTHER level, POST-1990.

Mother-level replacement for 09_extint.py (same output: out/extint_by_country.csv +
out/fig4_extint.png/.pdf). Forward leg via 02b.transport_pair_m, childless held fixed,
chained over post-1990 consecutive pairs. extensive (0<->1 first/last child) + intensive
(2nd, 3rd, ... among >=1) telescope to the total family-size margin.
"""
import importlib.util as _ilu
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
LINE = 3.00
OUT = _here.parent / "out"
CLEAN = M.CLEAN
NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India",
         "pak": "Pakistan", "idn": "Indonesia", "chn": "China",
         "phl": "Philippines", "zaf": "South Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi",
         "civ": "Côte d'Ivoire", "bfa": "Burkina Faso", "mli": "Mali",
         "ner": "Niger", "sen": "Senegal"}


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for iso, cfg in M.RUN.COUNTRIES.items():
        w = sorted(cfg["waves"])
        pairs = [(a, b) for a, b in zip(w[:-1], w[1:])
                 if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]
        if not pairs:
            continue
        ext = inten = tot = 0.0
        ok = False
        for y0, y1 in pairs:
            try:
                f = M.transport_pair_m(iso, y0, y1, LINE, "PROB")
            except Exception as e:
                print(f"  skip {iso} {y0}-{y1}: {e}"); continue
            ext += f["d_extensive"]; inten += f["d_intensive"]
            tot += f["H_base"] - f["H_cf"]; ok = True
        if ok:
            rows.append({"iso3": iso, "y0": pairs[0][0], "y1": pairs[-1][1],
                         "extensive": ext, "intensive": inten, "total": tot,
                         "addcheck": (ext + inten) - tot})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "extint_by_country.csv", index=False)

    print(f"[check] ext+int=total, max abs error: {df.addcheck.abs().max()*100:.5f}pp")
    g = df[df.total > 0.01]
    print(f"pooled (positive-margin): extensive {g.extensive.sum()/g.total.sum()*100:.0f}% / "
          f"intensive {g.intensive.sum()/g.total.sum()*100:.0f}%")

    p = df[df.iso3.isin(NAMES)].copy()
    p["label"] = p.iso3.map(NAMES)
    p = p[p.total > 0.005].sort_values("total")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    y = range(len(p))
    ax.barh(y, p.intensive * 100, height=0.62, color="#1a6840", zorder=3,
            label="Intensive (2nd, 3rd, … child)")
    ax.barh(y, p.extensive * 100, left=p.intensive * 100, height=0.62,
            color="#9ecae1", zorder=3, label="Extensive (first/last child, 0↔1)")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(list(y), p.label, fontsize=9)
    ax.set_xlabel("Contribution to the poverty decline (percentage points)", fontsize=10)
    ax.set_title("Fertility's poverty effect: mostly the INTENSIVE margin\n"
                 "(fewer 2nd/3rd children), with a smaller first-birth (0↔1) part",
                 fontsize=12, loc="left")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_extint.{e}", dpi=200)
    print("saved out/extint_by_country.csv, out/fig4_extint.png/.pdf")


if __name__ == "__main__":
    main()
