"""08_xyz.py — the three-denominator aggregate (2026-06-13 child-centered reframe).

The numerator is the family-size (kids) effect on poverty, on the FORWARD leg
(impose the later, lower-fertility distribution on the earlier wave). On this leg
baseline-childless households never gain children, so the people lifted are
exactly the with-children population and Y >= Z holds by construction (audit B1).

Per micro country, chained over consecutive pairs:
  numerators (people lifted, forward, summed over pairs):
    N_child = children lifted out of poverty by the kids margin
    N_wk    = all persons in with-children households lifted
    N_tot   = all persons lifted (= N_wk: childless never move on the fwd leg)
  denominators (OBSERVED endpoint declines, real populations each wave):
    D_child = decline in child poverty (rate among persons under 18 / children)
    D_wk    = decline in poverty among persons in with-children households
    D_tot   = decline in all-person poverty
  X = N_child / D_child ; Y = N_wk / D_wk ; Z = N_tot / D_tot.

Plus the CHILD denominator/composition split (the headline result): the child
effect is ~all DENOMINATOR (more resources per surviving child), with a small
ADVERSE composition channel — NOT a "fewer poor children counted" artifact.

X/Y are MICRO-ONLY (no credible child model layer; Z stays global in
05_aggregate.py). Outputs: out/xyz_by_country.csv + printed table.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_sp = _ilu.spec_from_file_location("transport", str(_here / "02_transport.py"))
transport = _ilu.module_from_spec(_sp); _sp.loader.exec_module(transport)
_sp3 = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
runner = _ilu.module_from_spec(_sp3); _sp3.loader.exec_module(runner)

LINE = runner.LINE
OUT = _here.parent / "out"


def observed_rates(df):
    """All-person, with-children-person, and child poverty rates (no transport)."""
    pw = (df.weight * df.n_members).to_numpy()
    poor = (df.welfare_pc < LINE).to_numpy()
    wk = (df.n_kids > 0).to_numpy()
    kidw = (df.weight * df.n_kids).to_numpy()
    H_tot = (pw * poor).sum() / pw.sum()
    H_wk = (pw * poor * wk).sum() / max((pw * wk).sum(), 1e-9)
    H_child = (kidw * poor).sum() / max(kidw.sum(), 1e-9)
    pop = pw.sum()
    pop_wk = (pw * wk).sum()
    n_children = kidw.sum()
    return H_tot, H_wk, H_child, pop, pop_wk, n_children


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:
            continue
        w = cfg["waves"]

        # chained forward-leg numerators + child denom/comp, summed over pairs
        N_child = N_wk = N_tot = c_denom = c_comp = 0.0
        leak = 0.0
        for y0, y1 in zip(w[:-1], w[1:]):
            f = transport.transport_pair(anch[y0], anch[y1], LINE, margin="kids",
                                         hold_childless=True)
            N_tot += f["H_base"] - f["H_cf"]
            N_wk += f["H_base_wk"] - f["H_cf_wk"]
            N_child += f["child_base"] - f["child_cf"]
            c_denom += f["child_base"] - f["child_denom"]
            c_comp += f["child_base"] - f["child_comp"]
            leak += f["H_base_wok"] - f["H_cf_wok"]   # must be ~0 on fwd leg

        r0 = observed_rates(anch[w[0]])
        r1 = observed_rates(anch[w[-1]])
        D_tot, D_wk, D_child = r0[0] - r1[0], r0[1] - r1[1], r0[2] - r1[2]
        # counts (person-weighted) at the start wave, for pooling
        pop0, popwk0, nchild0 = r0[3], r0[4], r0[5]

        rows.append({
            "iso3": iso, "y0": w[0], "y1": w[-1],
            "N_child": N_child, "N_wk": N_wk, "N_tot": N_tot,
            "c_denom": c_denom, "c_comp": c_comp, "leak_childless": leak,
            "D_child": D_child, "D_wk": D_wk, "D_tot": D_tot,
            "X": N_child / D_child if abs(D_child) > 1e-4 else np.nan,
            "Y": N_wk / D_wk if abs(D_wk) > 1e-4 else np.nan,
            "Z": N_tot / D_tot if abs(D_tot) > 1e-4 else np.nan,
            "pop0": pop0, "popwk0": popwk0, "nchild0": nchild0,
            # poor-person COUNT contributions (point 7): rate x the SAME start-
            # wave base the rate uses. Internally consistent with X/Y/Z; NOT
            # reconciled with 05_aggregate's global count (symmetric x PIP pop).
            "N_child_cnt": N_child * nchild0, "N_wk_cnt": N_wk * popwk0,
            "N_tot_cnt": N_tot * pop0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xyz_by_country.csv", index=False)

    # acceptance gate (audit): forward-leg childless leakage must be ~0
    maxleak = df.leak_childless.abs().max()
    print(f"[gate] max forward-leg childless leakage: {maxleak*100:.4f}pp "
          f"({'OK <0.01' if maxleak < 1e-4 else 'WARN'})")

    print("\n=== X/Y/Z by country (forward leg, chained; clean-decline only) ===")
    print(f"{'iso':4s} {'X_child':>7s} {'Y_wkids':>7s} {'Z_total':>7s} | "
          f"{'cDenom%':>7s} {'cComp%':>7s}")
    show = df[df.D_tot > 0.03].sort_values("Z", ascending=False)
    for _, x in show.iterrows():
        dpct = x.c_denom / x.N_child * 100 if abs(x.N_child) > 1e-4 else np.nan
        cpct = x.c_comp / x.N_child * 100 if abs(x.N_child) > 1e-4 else np.nan
        print(f"{x.iso3:4s} {x.X*100:6.0f}% {x.Y*100:6.0f}% {x.Z*100:6.0f}% | "
              f"{dpct:6.0f}% {cpct:6.0f}%")

    # micro-pooled aggregate (counts: rate x population base at start wave)
    g = df.dropna(subset=["X", "Y", "Z"])
    g = g[g.D_tot > 0]
    pooled_X = (g.N_child * g.nchild0).sum() / (g.D_child * g.nchild0).sum()
    pooled_Y = (g.N_wk * g.popwk0).sum() / (g.D_wk * g.popwk0).sum()
    pooled_Z = (g.N_tot * g.pop0).sum() / (g.D_tot * g.pop0).sum()
    print(f"\n=== micro-pooled (22 countries, counts-weighted) ===")
    print(f"  X (child poverty)            : {pooled_X*100:.0f}%")
    print(f"  Y (with-children poverty)    : {pooled_Y*100:.0f}%")
    print(f"  Z (total poverty)            : {pooled_Z*100:.0f}%   (Y>=Z: "
          f"{'OK' if pooled_Y >= pooled_Z else 'VIOLATED'})")
    cden = (g.c_denom * g.nchild0).sum() / (g.N_child * g.nchild0).sum()
    print(f"  child effect: {cden*100:.0f}% denominator, "
          f"{100-cden*100:.0f}% composition (adverse if negative numerator share)")
    # poor-person COUNT contributions (point 7), micro forward-leg
    print(f"  people lifted (counts): {g.N_child_cnt.sum()/1e6:.0f}M children, "
          f"{g.N_wk_cnt.sum()/1e6:.0f}M in with-children hh "
          f"(forward leg; NOT reconciled with 05's symmetric/PIP global count)")
    print("saved out/xyz_by_country.csv")


if __name__ == "__main__":
    main()
