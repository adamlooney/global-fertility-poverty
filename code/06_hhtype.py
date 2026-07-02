"""06_hhtype.py — household-type stratification + margin decomposition.

Three exhibits the pooled headline hides:

  PANEL A (descriptive, endpoints): poverty rate among persons in households
    WITH children vs CHILDLESS households, at the first and last wave, plus the
    childless population share. Motivates the split — poverty is 5-10x higher
    in with-children households and the childless share rose sharply everywhere.

  PANEL B (decomposition of the total decline): within-type rate changes vs the
    between-type COMPOSITION shift (people moving into low-poverty childless
    households) — the demographic channel a pooled number launders into growth.

  PANEL C (margin decomposition, chained): the symmetric family-size margin run
    on KIDS (fertility denominator), ADULTS (co-residence/nuclearization), and
    TOTAL household size, plus the kids margin restricted to the with-children
    population. kids + adults ~= total (interaction small). Adults/total are
    bounds (fixed-resources weaker for earning adults) — see c_offset robustness.

Outputs: out/hhtype_panelA.csv, out/hhtype_panelB.csv, out/margin_decomp.csv.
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


def chained_margin(anch, waves, margin):
    """Sum of consecutive-pair symmetric margin effects (total + with-kids)."""
    d_tot = d_wk = 0.0
    for y0, y1 in zip(waves[:-1], waves[1:]):
        r = transport.decompose(anch[y0], anch[y1], LINE, margin=margin)
        d_tot += r["d_sym"]
        d_wk += r["d_sym_wk"]
    return d_tot, d_wk


def main():
    OUT.mkdir(exist_ok=True)
    A, B, C = [], [], []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:
            continue
        w = cfg["waves"]
        d0, d1 = anch[w[0]], anch[w[-1]]

        hd = transport.hhtype_decompose(d0, d1, LINE)
        A.append({"iso3": iso, "y0": w[0], "y1": w[-1],
                  "H_withkids0": hd["H_withkids0"], "H_withkids1": hd["H_withkids1"],
                  "H_childless0": hd["H_childless0"], "H_childless1": hd["H_childless1"],
                  "share_childless0": hd["share_childless0"],
                  "share_childless1": hd["share_childless1"]})
        B.append({"iso3": iso, "decline": hd["decline"],
                  "within": hd["within"], "composition": hd["composition"],
                  "comp_share": hd["composition"] / hd["decline"]
                  if abs(hd["decline"]) > 1e-6 else np.nan})

        row = {"iso3": iso}
        for mg in ("kids", "adults", "total"):
            dt, dwk = chained_margin(anch, w, mg)
            row[f"{mg}"] = dt
            if mg == "kids":
                row["kids_withkids"] = dwk
        row["interaction"] = row["total"] - row["kids"] - row["adults"]
        C.append(row)
        print(f"  {iso}: kids {row['kids']*100:5.2f} adults {row['adults']*100:5.2f} "
              f"total {row['total']*100:5.2f} | comp {hd['composition']*100:4.1f}pp "
              f"of {hd['decline']*100:5.1f}pp decline")

    pa, pb, pc = pd.DataFrame(A), pd.DataFrame(B), pd.DataFrame(C)
    pa.to_csv(OUT / "hhtype_panelA.csv", index=False)
    pb.to_csv(OUT / "hhtype_panelB.csv", index=False)
    pc.to_csv(OUT / "margin_decomp.csv", index=False)

    print("\n=== PANEL A: poverty rate by household type (%) ===")
    show = pa.assign(**{c: (pa[c] * 100).round(1) for c in
                        ["H_withkids0", "H_withkids1", "H_childless0",
                         "H_childless1", "share_childless0", "share_childless1"]})
    print(show.to_string(index=False))

    print("\n=== PANEL C: margin decomposition, chained (pp) ===")
    sc = pc.assign(**{c: (pc[c] * 100).round(2) for c in
                      ["kids", "adults", "total", "kids_withkids", "interaction"]})
    print(sc[["iso3", "kids", "adults", "total", "interaction",
              "kids_withkids"]].to_string(index=False))
    # weighted-ish summary on the clean-decline countries
    big = pb[pb.decline > 0.05]
    print(f"\nmedian composition share of decline (clean-decline countries): "
          f"{(pb.loc[big.index, 'comp_share'].median())*100:.0f}%")
    print("saved out/hhtype_panelA.csv, hhtype_panelB.csv, margin_decomp.csv")


if __name__ == "__main__":
    main()
