"""p4_ipums_trends.py — Flavor-B input check: census fertility trends for the two
no-consumption-microdata countries the model layer most relies on (Bangladesh,
Vietnam). Reads the IPUMS-International per-census household parquets (real
children-per-household distributions; no welfare) and shows the leftward shift in
family size that drives the cross-country-borrowing transport.

Output: out/ipums_bgd_vnm_trends.csv + out/fig_ipumsB_trends.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IP = ROOT / "data" / "clean" / "ipums"
OUT = ROOT / "out"

WAVES = {"BGD": ([1991, 2001, 2011], "Bangladesh"),
         "VNM": ([1989, 1999, 2009, 2019], "Vietnam")}
KMAX = 5  # top category = 5+ children


def wmean(v, w):
    return float(np.average(v, weights=w))


def dist(df):
    """Weighted share of households by children count (0,1,2,3,4,5+)."""
    k = np.minimum(df.n_kids.to_numpy(), KMAX)
    w = df.weight.to_numpy().astype(float)
    return np.array([w[k == j].sum() for j in range(KMAX + 1)]) / w.sum()


def main():
    OUT.mkdir(exist_ok=True)
    rows, dists = [], {}
    for iso, (years, name) in WAVES.items():
        for y in years:
            df = pd.read_parquet(IP / f"hh_{iso.lower()}_{y}.parquet")
            w = df.weight.to_numpy().astype(float)
            rows.append({
                "iso3": iso, "country": name, "year": y,
                "n_hh": len(df),
                "kids_per_hh": wmean(df.n_kids, w),
                "hh_size": wmean(df.n_members, w),
                "urban": wmean(df.urban, w),
                "share_0kids": float(w[df.n_kids == 0].sum() / w.sum()),
                "share_4plus": float(w[df.n_kids >= 4].sum() / w.sum()),
            })
            dists[(iso, y)] = dist(df)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "ipums_bgd_vnm_trends.csv", index=False)
    print(tab.to_string(index=False))

    # figure: children-per-household distribution by census year, one panel each
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    xlab = ["0", "1", "2", "3", "4", "5+"]
    x = np.arange(KMAX + 1)
    for ax, (iso, (years, name)) in zip(axes, WAVES.items()):
        greys = plt.cm.viridis(np.linspace(0.15, 0.85, len(years)))
        for c, y in zip(greys, years):
            ax.plot(x, dists[(iso, y)] * 100, "-o", color=c, ms=5, lw=1.8,
                    label=f"{y} (mean {tab[(tab.iso3==iso)&(tab.year==y)].kids_per_hh.iloc[0]:.2f})")
        ax.set_title(f"{name}: children per household, by census",
                     fontsize=11, loc="left")
        ax.set_xticks(x); ax.set_xticklabels(xlab)
        ax.set_xlabel("Children in household")
        ax.legend(fontsize=8.5, frameon=False, title="Census (mean kids/hh)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eeeeee")
    axes[0].set_ylabel("Share of households (%)")
    fig.suptitle("IPUMS census fertility decline — the Flavor-B transport input",
                 fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_ipumsB_trends.{ext}", dpi=200)
    print("\nsaved out/ipums_bgd_vnm_trends.csv, out/fig_ipumsB_trends.png")


if __name__ == "__main__":
    main()
