"""Regenerate fig2_gradient at the MOTHER level from gradient_by_wave_mother.csv
(children per MOTHER, poorest minus richest consumption quintile)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "out"
g = pd.read_csv(OUT / "gradient_by_wave_mother.csv")
LONG = {"ind": "India", "bra": "Brazil", "mex": "Mexico", "chn": "China",
        "idn": "Indonesia", "pak": "Pakistan", "phl": "Philippines",
        "zaf": "South Africa"}
fig, ax = plt.subplots(figsize=(8.5, 6))
cmap = plt.get_cmap("tab10")
for i, (iso, name) in enumerate(LONG.items()):
    s = g[g.iso3 == iso].sort_values("year")
    if s.empty:
        continue
    ax.plot(s.year, s.gap, "-o", color=cmap(i), label=name, ms=4, lw=1.6)
ax.axhline(0, color="black", lw=1.0, ls="--")
ax.annotate("reversal line (poor & rich have equal fertility)",
            (ax.get_xlim()[0] + 1, 0.05), fontsize=8, color="#555555")
ax.set_ylabel("Fertility--income gradient\n"
              "(children per mother, poorest minus richest quintile)", fontsize=10)
ax.set_xlabel("Year", fontsize=10)
ax.set_title("The fertility--income gradient never reverses\n"
             "(poor mothers always have more children; gap compresses but stays > 0)",
             fontsize=12, loc="left")
ax.legend(fontsize=8.5, ncol=2, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eeeeee")
ax.set_ylim(bottom=-0.3)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig2_gradient.{ext}", dpi=200)
print("regenerated out/fig2_gradient.png/.pdf (mother level)")
