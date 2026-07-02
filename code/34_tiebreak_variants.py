"""34_tiebreak_variants.py — Gaussian-copula and mother-age tie-break variants.

Answers "what if, within equal-count ties, the counterfactual assignment mirrors
the observed welfare-fertility dependence (Gaussian copula at the survey's own
normal-scores correlation) or a demographic ordering (younger mothers, whose
fertility is least complete, receive the higher counterfactual counts)?"

Same conventions as 30_mother_results: post-1990 pair set (midpoint >= 1990,
both rosters), PROB linkage, seed 12345, $3.00 line; chained decline = official
PIP endpoint difference (matching script 27/30). Both variants are interior to
the welfare_asc/welfare_desc band by construction of the tie-break geometry.

Writes out/tiebreak_variants_mother.csv: iso3, tiebreaker, window, decline,
d_chained, share. Run BEFORE 11_make_paper_outputs.py.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
ROOT = _here.parent
OUT = ROOT / "out"
CLEAN = ROOT / "data" / "clean"
SEED = 12345
METHOD = "PROB"
LINE = 3.00
VARIANTS = ("gauss", "age")


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def post1990_pairs(iso, cfg):
    w = sorted(cfg["waves"])
    return [(a, b) for a, b in zip(w[:-1], w[1:])
            if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]


def main():
    rows = []
    for iso, cfg in M.RUN.COUNTRIES.items():
        pairs = post1990_pairs(iso, cfg)
        if not pairs:
            continue
        for tb in VARIANTS:
            rng = np.random.default_rng(SEED)
            d, used = 0.0, []
            for a, b in pairs:
                try:
                    d += M.decompose_pair(iso, a, b, LINE, METHOD, rng,
                                          tiebreaker=tb)["d_all"]
                    used.append((a, b))
                except Exception as e:                          # noqa: BLE001
                    print(f"  skip {iso} {a}-{b} [{tb}]: {e}")
            if not used:
                continue
            y0, y1 = used[0][0], used[-1][1]
            decl = M.pip_hc(iso, LINE, y0) - M.pip_hc(iso, LINE, y1)
            rows.append(dict(iso3=iso, tiebreaker=tb, window=f"{y0}-{y1}",
                             decline=decl, d_chained=d,
                             share=(d / decl if abs(decl) > 1e-9 else np.nan)))
            print(f"  {iso} [{tb}]: d={d*100:6.2f}pp  decline={decl*100:6.1f}pp"
                  + (f"  share={d/decl*100:4.0f}%" if abs(decl) > 1e-9 else ""))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tiebreak_variants_mother.csv", index=False)

    # pooled clean-decline shares (same convention as uncTieLo/Hi in 11_make)
    keep = df[(df.tiebreaker == VARIANTS[0]) & (df.decline > 0.10)].iso3
    for tb in VARIANTS:
        s = df[(df.tiebreaker == tb) & df.iso3.isin(keep)]
        print(f"POOLED clean-decline [{tb}]: "
              f"{s.d_chained.sum() / s.decline.sum() * 100:.0f}%")
    print("saved out/tiebreak_variants_mother.csv")


if __name__ == "__main__":
    main()
