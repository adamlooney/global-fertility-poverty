"""27_country_post1990.py — country-by-country fertility contribution to the $3 poverty
decline, POST-1990 era, mother-level (PROB). For each country: chain the consecutive
wave-pair mother transports whose midpoint is >=1990, against the observed official $3
decline over that window.

  decline_pp   = official PIP $3 headcount at window start - at window end (pp)
  fertility_pp = sum of consecutive-pair mother-level symmetric margins (pp), chained
  share        = fertility_pp / decline_pp (only where poverty fell; else report pp)

Output: out/country_post1990_3.00.csv + printed table.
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
LINE = 3.00
SEED = 12345

_POP = None
def pop_at(code, year):
    global _POP
    if _POP is None:
        d = pd.read_csv(M.PIP / M.LF[LINE])
        _POP = d[d.reporting_level == "national"]
    s = _POP[_POP.country_code == code]
    if s.empty:
        return np.nan
    i = (s.reporting_year - year).abs().idxmin()
    return float(s.loc[i, "reporting_pop"])


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def main():
    rows = []
    for iso, cfg in M.RUN.COUNTRIES.items():
        code = cfg["pip"]
        waves = sorted(cfg["waves"])
        pairs = [(a, b) for a, b in zip(waves[:-1], waves[1:])
                 if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]
        if not pairs:
            continue
        rng = np.random.default_rng(SEED)
        fert = 0.0
        used = []
        for a, b in pairs:
            try:
                fert += M.decompose_pair(iso, a, b, LINE, "PROB", rng)["d_all"]
                used.append((a, b))
            except Exception as e:
                print(f"  skip {iso} {a}-{b}: {e}")
        if not used:
            continue
        y0, y1 = used[0][0], used[-1][1]
        H0 = M.pip_hc(iso, LINE, y0); H1 = M.pip_hc(iso, LINE, y1)
        decl = (H0 - H1) * 100
        fert_pp = fert * 100
        pm = 0.5 * (pop_at(M.RUN.COUNTRIES[iso]["pip"], y0)
                    + pop_at(M.RUN.COUNTRIES[iso]["pip"], y1))
        rows.append(dict(iso=iso, window=f"{y0}-{y1}", n_pairs=len(used),
                         H_start=H0 * 100, H_end=H1 * 100, decline_pp=decl,
                         fertility_pp=fert_pp,
                         share=(fert_pp / decl if abs(decl) > 1e-9 else np.nan),
                         lifted_M=fert * pm / 1e6, decl_M=(H0 - H1) * pm / 1e6))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "country_post1990_3.00.csv", index=False)

    fell = df[df.decline_pp > 0.5].sort_values("share", ascending=False)
    rose = df[df.decline_pp <= 0.5].sort_values("decline_pp")
    print("=== $3 fertility contribution, POST-1990, mother-level (countries where poverty FELL) ===")
    print(f"{'iso':4} {'window':10} {'$3 start':>8} {'$3 end':>7} {'decline':>8} "
          f"{'fertility':>9} {'share':>6}")
    for _, r in fell.iterrows():
        print(f"{r.iso:4} {r.window:10} {r.H_start:7.1f}% {r.H_end:6.1f}% "
              f"{r.decline_pp:6.1f}pp {r.fertility_pp:7.2f}pp {r.share*100:5.0f}%")
    print("\n--- countries where $3 poverty was flat or rose (share undefined; pp only) ---")
    for _, r in rose.iterrows():
        print(f"{r.iso:4} {r.window:10} {r.H_start:7.1f}% {r.H_end:6.1f}% "
              f"{r.decline_pp:+6.1f}pp {r.fertility_pp:+7.2f}pp   (fertility a downward force)")
    if len(fell):
        pw = fell.lifted_M.sum() / fell.decl_M.sum() * 100
        print(f"\n--- how the country numbers aggregate ({len(fell)} declining countries) ---")
        print(f"  simple median share:        {fell.share.median()*100:.0f}%")
        print(f"  simple mean share:          {fell.share.mean()*100:.0f}%")
        print(f"  PEOPLE-WEIGHTED share:      {pw:.0f}%   "
              f"(= total fertility {fell.lifted_M.sum():.0f}M / total decline "
              f"{fell.decl_M.sum():.0f}M)")
        big = fell.sort_values("decl_M", ascending=False).head(3)
        print(f"  dominated by: " + ", ".join(
            f"{r.iso.upper()} ({r.decl_M:.0f}M decl, {r.share*100:.0f}%)"
            for _, r in big.iterrows()))
    print("saved out/country_post1990_3.00.csv")


if __name__ == "__main__":
    main()
