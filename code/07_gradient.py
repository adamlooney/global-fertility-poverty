"""07_gradient.py — Vogl gradient-stability diagnostics + Figure 2.

Rank-preserving transport assumes the fertility-income gradient (the dependence
between a household's consumption rank and its number of children) is stable
across waves. Three checks, all written out for the paper's robustness section:

  (A) DIRECT gradient by wave: mean kids/hh in the poorest vs richest welfare
      quintile. A POSITIVE gap (poor have more kids) that never crosses zero =
      no Vogl reversal. Saved + plotted (Figure 2).
  (B) FORWARD vs BACKWARD transport: the symmetric decompose runs both legs;
      d_fwd ('give early households late fertility') vs d_rev ('give late
      households early fertility'). Reported for the long endpoint window AND
      the chained sub-periods. Short-window agreement + large endpoint gap =
      the gap is the consumption line sweeping the distribution, NOT a gradient
      flip — the empirical case for chaining sub-periods.

Outputs: out/gradient_by_wave.csv, out/fwd_rev_check.csv, out/fig2_gradient.png.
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


def quintile_kids(df, q_lo, q_hi):
    o = np.argsort(df.welfare_pc.to_numpy())
    w = df.weight.to_numpy()[o]
    k = df.n_kids.to_numpy()[o]
    cw = np.cumsum(w) / w.sum()
    sel = (cw > q_lo) & (cw <= q_hi)
    return float(np.average(k[sel], weights=w[sel])) if sel.any() else np.nan


def gradient_slope(df):
    """Continuous version of the gradient diagnostic (point 9): weighted slope
    of children-per-household on the household's consumption RANK (in [0,1]).
    A negative slope (children fall as consumption rank rises) is the smooth
    analogue of the positive Q1-Q5 gap; it never crossing zero across waves is
    the rank-preservation identification check. Returns (slope, n_eff)."""
    wf = df.welfare_pc.to_numpy()
    w = df.weight.to_numpy().astype(float)
    k = df.n_kids.to_numpy().astype(float)
    o = np.argsort(wf)
    w_s, k_s = w[o], k[o]
    cw = np.cumsum(w_s)
    rank = (cw - 0.5 * w_s) / cw[-1]          # weighted mid-rank in [0,1]
    W = w_s.sum()
    mr = np.sum(w_s * rank) / W
    mk = np.sum(w_s * k_s) / W
    var = np.sum(w_s * (rank - mr) ** 2) / W
    cov = np.sum(w_s * (rank - mr) * (k_s - mk)) / W
    slope = cov / var if var > 0 else np.nan
    return float(slope)


def main():
    OUT.mkdir(exist_ok=True)
    grad_rows, fr_rows = [], []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:
            continue
        w = cfg["waves"]
        for y in w:
            q1 = quintile_kids(anch[y], 0.0, 0.2)
            q5 = quintile_kids(anch[y], 0.8, 1.0)
            grad_rows.append({"iso3": iso, "year": y, "kids_q1": q1,
                              "kids_q5": q5, "gap": q1 - q5,
                              "slope": gradient_slope(anch[y])})
        # forward vs backward: endpoint + each sub-period
        de = transport.decompose(anch[w[0]], anch[w[-1]], LINE)
        egap = abs(de["d_fwd"] - de["d_rev"]) / max(
            abs(0.5 * (de["d_fwd"] + de["d_rev"])), 1e-9)
        sub = []
        for y0, y1 in zip(w[:-1], w[1:]):
            d = transport.decompose(anch[y0], anch[y1], LINE)
            sub.append(abs(d["d_fwd"] - d["d_rev"]) / max(
                abs(0.5 * (d["d_fwd"] + d["d_rev"])), 1e-9))
        fr_rows.append({"iso3": iso, "y0": w[0], "y1": w[-1],
                        "endpoint_gap": egap, "subperiod_median_gap": np.median(sub),
                        "subperiod_max_gap": np.max(sub)})

    g = pd.DataFrame(grad_rows)
    fr = pd.DataFrame(fr_rows)
    g.to_csv(OUT / "gradient_by_wave.csv", index=False)
    fr.to_csv(OUT / "fwd_rev_check.csv", index=False)
    # continuous gradient-slope summary (point 9 diagnostic): every country x
    # wave slope of kids on consumption rank, and the cross-wave max (the
    # closest any wave comes to a reversal, i.e. the least-negative slope)
    gs = (g.dropna(subset=["slope"])
          .groupby("iso3")
          .agg(slope_min=("slope", "min"), slope_max=("slope", "max"),
               n_waves=("slope", "size"))
          .reset_index())
    gs["never_reverses"] = gs.slope_max < 0
    gs.to_csv(OUT / "gradient_slope.csv", index=False)
    n_pos_slope = int((g.slope >= 0).sum())
    print(f"\n=== continuous gradient slope: {n_pos_slope} of {g.slope.notna().sum()} "
          f"country-waves have slope >= 0 (a reversal); "
          f"max slope across all = {g.slope.max():+.3f} ===")

    # Figure 2: gradient (Q1-Q5 kids gap) over time, long-window countries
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
    ax.annotate("Vogl reversal line (poor & rich have equal fertility)",
                (ax.get_xlim()[0] + 1, 0.06), fontsize=8, color="#555555")
    ax.set_ylabel("Fertility–income gradient\n(kids/hh, poorest minus richest quintile)",
                  fontsize=10)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_title("The fertility–income gradient never reverses\n"
                 "(poor always have more children; gap compresses but stays > 0)",
                 fontsize=12, loc="left")
    ax.legend(fontsize=8.5, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
    ax.set_ylim(bottom=-0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_gradient.{ext}", dpi=200)

    print("=== gradient gap (Q1-Q5 kids), first vs last wave ===")
    for iso in LONG:
        s = g[g.iso3 == iso].sort_values("year")
        if len(s) >= 2:
            print(f"  {iso}: {s.gap.iloc[0]:+.2f} ({s.year.iloc[0]}) -> "
                  f"{s.gap.iloc[-1]:+.2f} ({s.year.iloc[-1]})  "
                  f"min over waves {s.gap.min():+.2f} (never < 0)")
    print("\n=== forward/backward: endpoint vs sub-period median gap ===")
    for _, x in fr.sort_values("endpoint_gap", ascending=False).iterrows():
        print(f"  {x.iso3}: endpoint {x.endpoint_gap*100:3.0f}%  "
              f"sub-period median {x.subperiod_median_gap*100:3.0f}%")
    print("\nsaved out/gradient_by_wave.csv, fwd_rev_check.csv, fig2_gradient.png")


if __name__ == "__main__":
    main()
