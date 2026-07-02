"""06_fig_headline.py — headline figure: total poverty change vs the
family-size (kids) margin, 22 countries, chained over each country's
full survey window.

One horizontal row per country: grey bar = total change in the $3.00
headcount (negative = poverty ROSE); colored bar = chained kids-margin
contribution (pp of poverty reduction). Countries sorted by total
decline. The visual claims: (1) the margin is large everywhere
(~3-13pp); (2) in every crisis/stagnation country the margin still
points down — fertility decline as poverty insurance.

Output: out/fig_headline_margins.png / .pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "out" / "p1_results.csv")

ch = d[d.kind == "CHAINED"].set_index("iso3")
# chained rows carry the full-window H0/H1; margin = d_sym (pp of reduction)
ch = ch.assign(total=ch.decline * 100, margin=ch.d_sym * 100)

NAMES = {"mex": "Mexico 1984-2024", "bra": "Brazil 1981-2023",
         "per": "Peru 1985-2023", "ind": "India 1987-2022",
         "pak": "Pakistan 1991-2024", "idn": "Indonesia 1993-2014",
         "chn": "China 1988-2002", "phl": "Philippines 1985-2009",
         "zaf": "South Africa 1993-2022", "gha": "Ghana 1991-2016",
         "eth": "Ethiopia 1999-2021", "rwa": "Rwanda 2000-2023",
         "ken": "Kenya 1992-2015", "uga": "Uganda 2009-2019",
         "tza": "Tanzania 2011-2017", "nga": "Nigeria 2010-2022",
         "mwi": "Malawi 2004-2019", "civ": "Côte d'Ivoire 1985-2021",
         "bfa": "Burkina Faso 2018-2021", "mli": "Mali 2018-2021",
         "ner": "Niger 2018-2021", "sen": "Senegal 2018-2021"}

ch = ch.loc[[k for k in NAMES if k in ch.index]]
ch["label"] = [NAMES[k] for k in ch.index]
ch = ch.sort_values("total")

fig, ax = plt.subplots(figsize=(9, 8.5))
y = range(len(ch))
ax.barh(y, ch.total, height=0.62, color="#c8c8c8", zorder=2,
        label="Total change in \\$3.00/day headcount")
colors = ["#1a6840" if t > 0 else "#b3322a" for t in ch.total]
ax.barh(y, ch.margin, height=0.30, color=colors, zorder=3,
        label="of which: family-size (kids) margin")
ax.axvline(0, color="black", lw=0.8, zorder=4)
ax.set_yticks(list(y), ch.label, fontsize=9)
ax.set_xlabel("Percentage points of poverty reduction "
              "(negative = poverty increased)", fontsize=10)
ax.set_title("Smaller families are a first-order force in measured "
             "poverty decline\n— and the cushion wherever poverty rose",
             fontsize=12, loc="left")
ax.legend(loc="lower right", fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#eeeeee", zorder=0)

for yi, (t, m) in enumerate(zip(ch.total, ch.margin)):
    if t != 0:
        ax.annotate(f"{100*m/t:.0f}%" if t > 3 and m > 0 else "",
                    (max(t, m) + 0.8, yi), va="center", fontsize=8,
                    color="#444444")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ROOT / "out" / f"fig_headline_margins.{ext}", dpi=200)
print("saved out/fig_headline_margins.png/.pdf")
print(ch[["label", "total", "margin"]].round(1).to_string(index=False))
