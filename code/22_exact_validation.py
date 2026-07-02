"""22_exact_validation.py — broaden the PROB-vs-EXACT validation beyond egy/idn.

The full rollout only ran the EXACT chain for egy/idn (02b requires EVERY wave to have
a mother-id). Many countries are EXACT in SOME waves. This validates PROB against EXACT
on every consecutive wave-PAIR where BOTH waves carry a usable mother-id (>=50% of
children linked), at the $3.00 line, all-person:
  - per pair: HH / PROB / EXACT family-size margin (d_all) + the per-pair share,
  - per EXACT wave: child->mother agreement (PROB vs EXACT, where both assigned).
Output: out/exact_validation.csv + a printed summary (does PROB ~ EXACT broadly?).
Reuses 02b_transport_mother (decompose_pair) so the arithmetic is identical to the
rollout. Read-only wrt rosters; writes only out/exact_validation.csv.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
CLEAN = M.CLEAN
OUT = M.OUT
LINE = 3.00
SEED = 12345


def exact_cov(iso, year):
    p = CLEAN / f"roster_{iso}_{year}.parquet"
    if not p.exists():
        return 0.0
    r = pd.read_parquet(p, columns=["is_child", "exact_mother"])
    k = r[r.is_child == 1]
    return (k.exact_mother > 0).mean() if len(k) else 0.0


def agree_wave(iso, year):
    p = CLEAN / f"roster_{iso}_{year}.parquet"
    r = pd.read_parquet(p, columns=["is_child", "exact_mother", "prob_mother"])
    k = r[(r.is_child == 1) & (r.exact_mother > 0) & (r.prob_mother > 0)]
    return ((k.exact_mother == k.prob_mother).mean() if len(k) else np.nan), len(k)


def main():
    rows = []
    for iso in M.RUN.COUNTRIES:
        waves = M.waves_of(iso)
        feas = {y for y in waves if exact_cov(iso, y) >= 0.5}
        pairs = [(a, b) for a, b in zip(waves[:-1], waves[1:]) if a in feas and b in feas]
        if not pairs:
            continue
        for (a, b) in pairs:
            res = {}
            for method in ("HH", "PROB", "EXACT"):
                rng = np.random.default_rng(SEED)
                d = M.decompose_pair(iso, a, b, LINE, method, rng)
                res[method] = d
            decl = res["HH"]["decline"]
            ag, n = agree_wave(iso, b)
            rows.append({
                "iso": iso, "pair": f"{a}-{b}", "decline_pp": decl * 100,
                "hh_margin_pp": res["HH"]["d_all"] * 100,
                "prob_margin_pp": res["PROB"]["d_all"] * 100,
                "exact_margin_pp": res["EXACT"]["d_all"] * 100,
                "prob_exact_gap_pp": (res["PROB"]["d_all"] - res["EXACT"]["d_all"]) * 100,
                "hh_exact_gap_pp": (res["HH"]["d_all"] - res["EXACT"]["d_all"]) * 100,
                "child_mother_agree": ag, "n_kids_both": n})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exact_validation.csv", index=False)
    print(f"EXACT-feasible pairs across {df.iso.nunique()} countries: {len(df)}")
    print(df.to_string(index=False))
    print("\n=== SUMMARY ===")
    print(f"countries with >=1 EXACT-feasible pair: {sorted(df.iso.unique())}")
    print(f"median |PROB-EXACT| margin gap: {df.prob_exact_gap_pp.abs().median():.2f}pp")
    print(f"median |HH-EXACT|   margin gap: {df.hh_exact_gap_pp.abs().median():.2f}pp")
    print(f"median child->mother agreement: {df.child_mother_agree.median()*100:.1f}%")
    print(f"HH further from EXACT than PROB in "
          f"{(df.hh_exact_gap_pp.abs() > df.prob_exact_gap_pp.abs()).mean()*100:.0f}% of pairs")
    print("saved out/exact_validation.csv")


if __name__ == "__main__":
    main()
