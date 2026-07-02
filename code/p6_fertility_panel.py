"""p6_fertility_panel.py — Phase B (idea #1): document the long-horizon fertility
decline from IPUMS censuses (completed fertility = children ever born, women 40-49),
reaching back before consumption surveys exist.

Outputs:
  out/fig_ipums_fertility.png/pdf  — CEB(40-49) by census year, all countries, pre-1990
                                     emphasized; a few labelled.
  out/tab_ipums_coverage.tex       — census coverage by region x decade.
  out/numbers_ipums.tex            — \newcommand macros for the paper (counts, declines).
Light validation: CEB vs kids-per-mother coherence; census kids/hh vs UN kbar.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
pan = pd.read_csv(OUT / "ipums_fertility_panel.csv")
pan = pan[pan.hh_grouping_ok == 1].copy()

# ---- validation -------------------------------------------------------------
ceb = pan[pan.ceb_4049.notna()]
coh = ceb[["ceb_4049", "kids_per_mother"]].corr().iloc[0, 1]
# monotone CEB decline across each country's censuses (first vs last)
mono = []
for iso, g in ceb.sort_values("year").groupby("iso3"):
    if len(g) >= 2:
        mono.append(g.ceb_4049.iloc[-1] <= g.ceb_4049.iloc[0])
p0 = ROOT / "data" / "clean" / "p0_inputs.csv"
kbar_chk = np.nan
if p0.exists():
    u = pd.read_csv(p0)[["iso3", "year", "kbar"]]
    u.iso3 = u.iso3.str.upper()
    mc = pan.merge(u, on=["iso3", "year"], how="inner")
    if len(mc):
        kbar_chk = mc[["kids_per_hh", "kbar"]].corr().iloc[0, 1]
print(f"validation: CEB~kids/mother corr {coh:.3f} | "
      f"CEB falls 1st->last in {np.mean(mono)*100:.0f}% of {len(mono)} countries | "
      f"census kids/hh ~ UN kbar corr {kbar_chk:.3f}")

# ---- Figure: CEB(40-49) long-horizon ---------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 6))
big = ceb.groupby("iso3").filter(lambda g: len(g) >= 3)
for iso, g in big.groupby("iso3"):
    g = g.sort_values("year")
    ax.plot(g.year, g.ceb_4049, "-", color="#cccccc", lw=0.8, zorder=1)
HI = {"BRA": "#1f77b4", "MEX": "#ff7f0e", "IDN": "#2ca02c",
      "KEN": "#d62728", "ETH": "#9467bd", "CHN": "#8c564b"}
for iso, col in HI.items():
    g = ceb[ceb.iso3 == iso].sort_values("year")
    if len(g):
        ax.plot(g.year, g.ceb_4049, "-o", color=col, lw=2, ms=4, label=iso, zorder=3)
ax.axvspan(1955, 1990, color="#f4f4f4", zorder=0)
ax.text(1962, 0.6, "pre-1990:\nbefore most\nconsumption surveys", fontsize=8.5,
        color="#666666", va="bottom")
ax.set_xlabel("Census year")
ax.set_ylabel("Completed fertility (children ever born, women 40-49)")
ax.set_title("Fertility fell for decades before incomes were measured — IPUMS censuses",
             fontsize=11.5, loc="left")
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
ax.set_xlim(1955, 2022); ax.set_ylim(0, 8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#eeeeee")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_ipums_fertility.{ext}", dpi=170)
print("saved out/fig_ipums_fertility.png")

# ---- Coverage table by region x decade -------------------------------------
REGION = {  # light UN-ish grouping for the countries we use
    "SSA": set("BFA BWA CMR ETH GHA GIN KEN LBR LSO MLI MOZ MWI NGA RWA SEN SLE "
               "TGO TZA UGA ZMB ZWE NER SDN".split()),
    "MENA": set("EGY IRN IRQ JOR MAR TUR PSE".split()),
    "S/E Asia": set("BGD IDN KHM LAO MMR MNG NPL PAK PHL THA VNM CHN MYS".split()),
    "LAC": set("ARG BOL BRA CHL COL CRI DOM ECU GTM HND HTI JAM MEX NIC PAN PRY "
               "PER SUR TTO URY VEN SLV".split()),
}
def reg(iso):
    for r, s in REGION.items():
        if iso in s:
            return r
    return "Other"
pan["region"] = pan.iso3.map(reg)
pan["decade"] = (pan.year // 10 * 10).astype(int)
piv = pan.pivot_table(index="region", columns="decade", values="iso3",
                      aggfunc="count", fill_value=0)
lines = ["\\begin{tabular}{l" + "r" * len(piv.columns) + "}", "\\hline",
         "Region & " + " & ".join(f"{c}s" for c in piv.columns) + " \\\\", "\\hline"]
for r, row in piv.iterrows():
    lines.append(f"{r} & " + " & ".join(str(int(x)) for x in row) + " \\\\")
lines += ["\\hline", "\\end{tabular}"]
(OUT / "tab_ipums_coverage.tex").write_text("\n".join(lines))
print("saved out/tab_ipums_coverage.tex")

# ---- Macros for the paper ---------------------------------------------------
nctry = pan.iso3.nunique()
ncen = len(pan)
npre = int((pan.year < 1990).sum())
ncpre = pan[pan.year < 1990].iso3.nunique()
earliest = int(pan.year.min())
# median completed-fertility decline first->last among CEB countries
decl = []
for iso, g in ceb.sort_values("year").groupby("iso3"):
    if len(g) >= 2:
        decl.append(g.ceb_4049.iloc[0] - g.ceb_4049.iloc[-1])
med_decl = float(np.median(decl))
mac = {
    "ipumsNcountries": nctry, "ipumsNcensuses": ncen,
    "ipumsNpre": npre, "ipumsNctrypre": ncpre, "ipumsEarliest": earliest,
    "ipumsMedCEBdecline": f"{med_decl:.1f}",
    "ipumsCEBcorr": f"{coh:.2f}",
}
(OUT / "numbers_ipums.tex").write_text(
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
print("saved out/numbers_ipums.tex")
print(f"\nidea #1: {nctry} countries, {ncen} censuses, {npre} pre-1990 "
      f"({ncpre} countries), earliest {earliest}; median completed-fertility "
      f"decline {med_decl:.1f} births")
