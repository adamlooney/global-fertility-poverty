"""30_mother_results.py — mother-level analogue of p1_results.csv.

Produces out/p1_results_mother.csv: one row per consecutive wave PAIR (kind='pair')
plus one chained row per country (kind='CHAINED'), over the SAME canonical post-1990
pair set as script 27 (midpoint >= 1990, both rosters present). Columns mirror the
subset of p1_results that 11_make_paper_outputs.py consumes, but every transport
object is computed by the MOTHER engine (02b, PROB linkage):

  pair    : iso3, pair, kind, H0, H1, decline, d_sym (=d_all), d_sym_lo/hi (tie-break
            Manski bounds), dr_growth, dr_redist (transport-invariant), child_H0/H1,
            d_child_fwd.
  CHAINED : summed decline / d_sym / d_sym_lo/hi over the pairs; child_H0 = first
            pair's, child_H1 = last pair's.

Acceptance check (printed): CHAINED d_sym / decline reproduces country_post1990_{LINE}.csv
(same engine, same pair set), and d_sym lies inside [d_sym_lo, d_sym_hi] for every pair.
"""
import importlib.util as _ilu
import sys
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


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def post1990_pairs(iso, cfg):
    w = sorted(cfg["waves"])
    return [(a, b) for a, b in zip(w[:-1], w[1:])
            if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]


def main(line=3.00):
    rows = []
    for iso, cfg in M.RUN.COUNTRIES.items():
        pairs = post1990_pairs(iso, cfg)
        if not pairs:
            continue
        rng = np.random.default_rng(SEED)
        prs = []
        for a, b in pairs:
            try:
                dp = M.decompose_pair(iso, a, b, line, METHOD, rng)
                bd = M.sym_bounds_m(iso, a, b, line, METHOD)
                dr = M.dr_pair(iso, a, b, line)
            except Exception as e:                               # noqa: BLE001
                print(f"  skip {iso} {a}-{b}: {e}")
                continue
            prs.append(dict(
                iso3=iso, pair=f"{a}-{b}", kind="pair",
                H0=dp["H0"], H1=dp["H1"], decline=dp["decline"],
                d_sym=dp["d_all"], d_sym_lo=bd["d_sym_lo"], d_sym_hi=bd["d_sym_hi"],
                dr_growth=dr["dr_growth"], dr_redist=dr["dr_redist"],
                child_H0=dp["child_H0"], child_H1=dp["child_H1"],
                d_child_fwd=dp["d_child"]))
        if not prs:
            continue
        rows.extend(prs)
        s = lambda k: float(sum(p[k] for p in prs))
        # CHAINED decline = OFFICIAL PIP endpoint difference (the denominator the
        # paper decomposes), matching script 27 exactly. Summed anchored per-pair
        # declines diverge from this only for the income->consumption concept-break
        # endpoint (China 1988), where pip_hc and the by-cell anchor pick different
        # PIP rows; pip_hc is canonical so tab_countries "All" == country_post1990.
        y0 = int(pairs[0][0]); y1 = int(pairs[-1][1])
        H0 = M.pip_hc(iso, line, y0); H1 = M.pip_hc(iso, line, y1)
        rows.append(dict(
            iso3=iso, pair=f"{y0}-{y1}", kind="CHAINED", H0=H0, H1=H1,
            decline=H0 - H1, d_sym=s("d_sym"),
            d_sym_lo=s("d_sym_lo"), d_sym_hi=s("d_sym_hi"),
            dr_growth=np.nan, dr_redist=np.nan,
            child_H0=prs[0]["child_H0"], child_H1=prs[-1]["child_H1"],
            d_child_fwd=s("d_child_fwd")))
    df = pd.DataFrame(rows)
    suffix = "" if abs(line - 3.00) < 1e-9 else f"_{line:.2f}"
    df.to_csv(OUT / f"p1_results_mother{suffix}.csv", index=False)

    # ---- acceptance checks ----
    bad = df[(df.kind == "pair") &
             ~((df.d_sym >= df.d_sym_lo - 1e-9) & (df.d_sym <= df.d_sym_hi + 1e-9))]
    print(f"saved out/p1_results_mother{suffix}.csv  ({len(df)} rows, "
          f"{(df.kind=='CHAINED').sum()} countries)")
    print(f"  bounds violated in {len(bad)} pairs"
          + ("" if not len(bad) else ":\n" + bad[["iso3", "pair", "d_sym_lo",
             "d_sym", "d_sym_hi"]].to_string(index=False)))
    cp = OUT / f"country_post1990_{line:.2f}.csv"
    if cp.exists():
        c27 = pd.read_csv(cp).set_index("iso")
        ch = df[df.kind == "CHAINED"].set_index("iso3")
        cmp = ch.assign(share=ch.d_sym / ch.decline).join(
            c27[["share"]].rename(columns={"share": "share27"}))
        cmp["diff_pp"] = (cmp.share - cmp.share27).abs() * 100
        worst = cmp.diff_pp.dropna().max()
        print(f"  vs country_post1990: max |share diff| = {worst:.2f}pp "
              f"({'OK' if worst < 0.5 else 'CHECK — should be ~0'})")
        if worst >= 0.5:
            print(cmp[["share", "share27", "diff_pp"]].dropna()
                  .sort_values("diff_pp", ascending=False).head(6).to_string())


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 3.00)
