"""12_heterogeneity.py — point 13: explain cross-country variation in the
family-size share with an ILLUSTRATIVE three-factor approximation plus a
four-group classification.

  family-size effect  ~  d(children/hh)  x  density of households near the line
                         x  poverty-family-size gradient

This is an approximation, NOT an identity: the product will not telescope to the
exact chained d_sym, so we report the product ALONGSIDE the actual chained margin
and let the gap show. The grouping (growth-dominated / slow-late-stage /
high-fertility-stagnation / large-poor-population) organizes the country
narrative in the paper rather than carrying an estimate.

Output: out/heterogeneity.csv + printed table.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent


def _load(fname, name):
    sp = _ilu.spec_from_file_location(name, str(_here / fname))
    m = _ilu.module_from_spec(sp); sp.loader.exec_module(m)
    return m


transport = _load("02_transport.py", "transport")
runner = _load("03_run_phase1.py", "runner")
LINE = runner.LINE
OUT = _here.parent / "out"

# countries the paper names per group (the rule below tags the rest)
NAMED = {"chn": "growth-dominated", "idn": "growth-dominated",
         "mex": "slow / late-stage", "bra": "slow / late-stage",
         "ind": "large poor-population", "pak": "large poor-population"}


def factors(df0, df1, line):
    """Three illustrative drivers measured at the endpoints (y0 for the levels)."""
    pw0 = (df0.weight * df0.n_members).to_numpy()
    poor_hh = (df0.welfare_pc < line).to_numpy()
    hw = df0.weight.to_numpy()
    k0 = df0.n_kids.to_numpy()
    # (1) decline in children per household (household-weighted mean)
    dk = (np.average(df0.n_kids, weights=df0.weight)
          - np.average(df1.n_kids, weights=df1.weight))
    # (2) density of persons within +-25% of the poverty line at y0 (the mass
    #     that a denominator shift can push across the line)
    band = ((df0.welfare_pc >= 0.75 * line)
            & (df0.welfare_pc <= 1.25 * line)).to_numpy()
    dens = (pw0 * band).sum() / pw0.sum()
    # (3) poverty-family-size gradient: poor minus non-poor mean kids/hh at y0
    wp, wn = (hw * poor_hh).sum(), (hw * ~poor_hh).sum()
    grad = ((hw * poor_hh * k0).sum() / max(wp, 1e-9)
            - (hw * ~poor_hh * k0).sum() / max(wn, 1e-9))
    return dk, dens, grad


def classify(iso, decline, share):
    if iso in NAMED and decline >= 0.05:
        return NAMED[iso]
    if decline < 0.05:
        return "high-fertility / stagnation"
    if share is None or np.isnan(share):
        return "n/a"
    if share < 0.20:
        return "growth-dominated"
    if share >= 0.30:
        return "slow / late-stage"
    return "mixed"


def main():
    r = pd.read_csv(OUT / "p1_results.csv")
    ch = r[r.kind == "CHAINED"].set_index("iso3")
    rows = []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:  # noqa: BLE001
            continue
        w = cfg["waves"]
        dk, dens, grad = factors(anch[w[0]], anch[w[-1]], LINE)
        actual = float(ch.loc[iso, "d_sym"]) if iso in ch.index else np.nan
        decline = float(ch.loc[iso, "decline"]) if iso in ch.index else np.nan
        share = actual / decline if decline and abs(decline) > 1e-6 else np.nan
        rows.append(dict(iso3=iso, d_children_per_hh=dk, density_near_line=dens,
                         pov_familysize_gradient=grad, product_approx=dk * dens * grad,
                         actual_dsym=actual, decline=decline, share=share,
                         group=classify(iso, decline if not np.isnan(decline) else 0,
                                        share)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "heterogeneity.csv", index=False)
    print("=== heterogeneity: 3-factor approximation (ILLUSTRATIVE, not exact) ===")
    cols = ["iso3", "d_children_per_hh", "density_near_line",
            "pov_familysize_gradient", "product_approx", "actual_dsym",
            "share", "group"]
    print(df[cols].round(3).to_string(index=False))
    print("saved out/heterogeneity.csv")


if __name__ == "__main__":
    main()
