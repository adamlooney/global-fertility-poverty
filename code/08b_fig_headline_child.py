"""08b_fig_headline_child.py — Figure 1 (child-centered reframe).

Per country: the observed CHILD-poverty decline (grey) and the part delivered by
the family-size (fertility) margin (green), with the fertility contribution to
WITH-CHILDREN-household poverty marked (blue dot). Forward leg, chained, childless
held fixed — the X/Y/Z aggregate's per-country pieces (out/xyz_by_country.csv).
Sorted by child-poverty decline. The X% labels = fertility share of the child-
poverty decline.

Output: out/fig1_child_margins.png / .pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "out" / "xyz_by_country.csv")
for c in ["N_child", "N_wk", "D_child"]:
    d[c] = d[c] * 100

NAMES = {"mex": "Mexico", "bra": "Brazil", "per": "Peru", "ind": "India",
         "pak": "Pakistan", "idn": "Indonesia", "chn": "China",
         "phl": "Philippines", "zaf": "South Africa", "gha": "Ghana",
         "eth": "Ethiopia", "rwa": "Rwanda", "ken": "Kenya", "uga": "Uganda",
         "tza": "Tanzania", "nga": "Nigeria", "mwi": "Malawi",
         "civ": "Côte d'Ivoire", "bfa": "Burkina Faso", "mli": "Mali",
         "ner": "Niger", "sen": "Senegal"}

# substantial-decline countries (child poverty fell enough that a share is
# meaningful and the fertility margin doesn't exceed the decline)
d = d[(d.D_child > 10) & (d.N_child <= d.D_child)].copy()
d["label"] = d.iso3.map(NAMES)
d = d.sort_values("D_child")

fig, ax = plt.subplots(figsize=(9, 8))
y = range(len(d))
ax.barh(y, d.D_child, height=0.62, color="#cfcfcf", zorder=2,
        label="Observed child-poverty decline")
ax.barh(y, d.N_child, height=0.34, color="#1a6840", zorder=3,
        label="of which: family-size (fertility) margin")
ax.scatter(d.N_wk, list(y), color="#2c6fb5", s=20, zorder=4,
           label="fertility margin on with-children-hh poverty")
ax.set_yticks(list(y), d.label, fontsize=9)
ax.set_xlabel("Percentage points (child-poverty headcount)", fontsize=10)
ax.set_title("Smaller families and the fall in CHILD poverty\n"
             "(green = fertility's share of the child-poverty decline)",
             fontsize=12, loc="left")
for yi, (dc, nc) in enumerate(zip(d.D_child, d.N_child)):
    if dc > 3:
        ax.annotate(f"{100*nc/dc:.0f}%", (dc + 0.6, yi), va="center",
                    fontsize=8, color="#444444")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee", zorder=0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "out" / f"fig1_child_margins.{ext}", dpi=200)
print("saved out/fig1_child_margins.png/.pdf")
print(d[["label", "D_child", "N_child", "N_wk"]].round(1).to_string(index=False))
