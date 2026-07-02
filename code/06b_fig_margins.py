"""06b_fig_margins.py — [DEPRECATED 2026-06-13 — DO NOT USE FOR THE PAPER]

This figure splits the household-size denominator into a FERTILITY (kids) and a
CO-RESIDENCE (adults) margin. The adult margin holds household consumption fixed
while changing the number of adults, which treats EARNERS as dependents — wrong.
At the earner benchmark (adult_earn~1) the adult effect shrinks/flips, so the
"co-residence offsets fertility" reading (esp. Ethiopia/India) is an artifact.

Per the PLAN.md 2026-06-13 reframe, the paper conditions on children and this
figure is REPLACED by the extensive/intensive (0->1 vs count) split. Kept only
for reference; not regenerated for the paper.

Output: out/fig_margins_decomp.png / .pdf  (stale)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "out" / "margin_decomp.csv").set_index("iso3")
for c in ["kids", "adults", "total"]:
    m[c] = m[c] * 100

NAMES = {"eth": "Ethiopia", "ind": "India", "mli": "Mali", "gha": "Ghana",
         "uga": "Uganda", "rwa": "Rwanda", "ner": "Niger", "bfa": "Burkina Faso",
         "mwi": "Malawi", "mex": "Mexico", "sen": "Senegal", "per": "Peru",
         "bra": "Brazil", "pak": "Pakistan", "nga": "Nigeria", "chn": "China",
         "phl": "Philippines", "tza": "Tanzania", "idn": "Indonesia",
         "ken": "Kenya", "zaf": "South Africa", "civ": "Côte d'Ivoire"}
m = m.loc[[k for k in NAMES if k in m.index]]
m["label"] = [NAMES[k] for k in m.index]
m = m.sort_values("total")

fig, ax = plt.subplots(figsize=(9, 8.5))
y = range(len(m))
# kids margin (green, from zero)
ax.barh(y, m.kids, height=0.55, color="#1a6840", zorder=3, label="Fertility (kids) margin")
# adult margin stacked beyond kids; blue if reinforcing (kids same sign), red if offsetting
adult_left = m.kids.where(m.adults >= 0, m.kids + m.adults)
colors = ["#2c6fb5" if a >= 0 else "#b3322a" for a in m.adults]
ax.barh(y, m.adults, height=0.55, left=m.kids, color=colors, zorder=3,
        label="Co-residence (adults): reinforces / offsets")
# total household-size effect marker
ax.scatter(m.total, list(y), color="black", s=22, zorder=5, label="Total household-size effect")
ax.axvline(0, color="black", lw=0.8, zorder=4)
ax.set_yticks(list(y), m.label, fontsize=9)
ax.set_xlabel("Contribution to the poverty decline (percentage points)", fontsize=10)
ax.set_title("The household-size dividend = fertility + co-residence\n"
             "Falling fertility is the engine; co-residence sometimes offsets it "
             "(Ethiopia, India)", fontsize=12, loc="left")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee", zorder=0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "out" / f"fig_margins_decomp.{ext}", dpi=200)
print("saved out/fig_margins_decomp.png/.pdf")
