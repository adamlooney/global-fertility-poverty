"""08m_xyz.py — X/Y/Z three-denominator aggregate, MOTHER level, POST-1990.

Mother-level replacement for 08_xyz.py (same output columns + filename
out/xyz_by_country.csv, so 11_make_paper_outputs reads it unchanged). Numerators come
from the mother transport (02b.transport_pair_m, forward leg, childless held fixed); the
window is post-1990 (consecutive pairs with midpoint >=1990), matching the country table
(script 27). X = child / D_child, Y = with-kids / D_wk, Z = all-person / D_tot; plus the
child denominator-vs-composition split.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
LINE = 3.00
OUT = _here.parent / "out"
CLEAN = M.CLEAN


def observed_rates(df):
    pw = (df.weight * df.n_members).to_numpy()
    poor = (df.welfare_pc < LINE).to_numpy()
    wk = (df.n_kids > 0).to_numpy()
    kidw = (df.weight * df.n_kids).to_numpy()
    return ((pw * poor).sum() / pw.sum(),
            (pw * poor * wk).sum() / max((pw * wk).sum(), 1e-9),
            (kidw * poor).sum() / max(kidw.sum(), 1e-9),
            pw.sum(), (pw * wk).sum(), kidw.sum())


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
        N_child = N_wk = N_tot = c_denom = c_comp = leak = 0.0
        ok = []
        for y0, y1 in pairs:
            try:
                f = M.transport_pair_m(iso, y0, y1, LINE, "PROB")
            except Exception as e:
                print(f"  skip {iso} {y0}-{y1}: {e}"); continue
            N_tot += f["H_base"] - f["H_cf"]
            N_wk += f["H_base_wk"] - f["H_cf_wk"]
            N_child += f["child_base"] - f["child_cf"]
            c_denom += f["child_base"] - f["child_denom"]
            c_comp += f["child_base"] - f["child_comp"]
            leak += f["H_base_wok"] - f["H_cf_wok"]
            ok.append((y0, y1))
        if not ok:
            continue
        y0w, y1w = ok[0][0], ok[-1][1]
        r0 = observed_rates(M.hh_anchored(iso, y0w, LINE))
        r1 = observed_rates(M.hh_anchored(iso, y1w, LINE))
        D_tot, D_wk, D_child = r0[0] - r1[0], r0[1] - r1[1], r0[2] - r1[2]
        pop0, popwk0, nchild0 = r0[3], r0[4], r0[5]
        rows.append({
            "iso3": iso, "y0": y0w, "y1": y1w,
            "N_child": N_child, "N_wk": N_wk, "N_tot": N_tot,
            "c_denom": c_denom, "c_comp": c_comp, "leak_childless": leak,
            "D_child": D_child, "D_wk": D_wk, "D_tot": D_tot,
            "X": N_child / D_child if abs(D_child) > 1e-4 else np.nan,
            "Y": N_wk / D_wk if abs(D_wk) > 1e-4 else np.nan,
            "Z": N_tot / D_tot if abs(D_tot) > 1e-4 else np.nan,
            "pop0": pop0, "popwk0": popwk0, "nchild0": nchild0,
            "N_child_cnt": N_child * nchild0, "N_wk_cnt": N_wk * popwk0,
            "N_tot_cnt": N_tot * pop0})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xyz_by_country.csv", index=False)

    maxleak = df.leak_childless.abs().max()
    print(f"[gate] max forward-leg childless leakage: {maxleak*100:.4f}pp "
          f"({'OK <0.01' if maxleak < 1e-4 else 'WARN'})")
    g = df.dropna(subset=["X", "Y", "Z"]); g = g[g.D_tot > 0]
    pX = (g.N_child * g.nchild0).sum() / (g.D_child * g.nchild0).sum()
    pY = (g.N_wk * g.popwk0).sum() / (g.D_wk * g.popwk0).sum()
    pZ = (g.N_tot * g.pop0).sum() / (g.D_tot * g.pop0).sum()
    cden = (g.c_denom * g.nchild0).sum() / (g.N_child * g.nchild0).sum()
    print(f"=== micro-pooled MOTHER-level (post-1990, counts-weighted) ===")
    print(f"  X child={pX*100:.0f}%  Y with-kids={pY*100:.0f}%  Z total={pZ*100:.0f}%  "
          f"(Y>=Z {'OK' if pY >= pZ else 'VIOLATED'})")
    print(f"  child effect: {cden*100:.0f}% denominator / {100-cden*100:.0f}% composition")
    print(f"  people lifted: {g.N_child_cnt.sum()/1e6:.0f}M children, "
          f"{g.N_wk_cnt.sum()/1e6:.0f}M in with-children hh")
    show = df[df.D_tot > 0.03].sort_values("Z", ascending=False)
    print(f"\n{'iso':4} {'X':>4} {'Y':>4} {'Z':>4} | {'cDen':>5} {'cComp':>5}")
    for _, x in show.iterrows():
        d = x.c_denom / x.N_child * 100 if abs(x.N_child) > 1e-4 else np.nan
        c = x.c_comp / x.N_child * 100 if abs(x.N_child) > 1e-4 else np.nan
        print(f"{x.iso3:4} {x.X*100:3.0f}% {x.Y*100:3.0f}% {x.Z*100:3.0f}% | "
              f"{d:4.0f}% {c:4.0f}%")
    print("saved out/xyz_by_country.csv")


if __name__ == "__main__":
    main()
