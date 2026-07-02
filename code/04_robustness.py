"""04_robustness.py — variant sensitivity of the chained kids-margin share.

Variants (per PLAN.md / Phase 0 conventions):
  baseline      replicates 03_run_phase1 chained results (consistency check)
  offset_05     each removed child also removes 5% of the household budget
  offset_10     ... 10% (Phase 0 convention: budget x (1-d)^(k - k_cf))
  scale_sqrt    welfare divisor = sqrt(household size), re-anchored per wave
  scale_child05 welfare divisor = adults + 0.5*kids, re-anchored per wave
  scale_oecdmod OECD-modified: 1 + 0.5*(adults-1) + 0.3*kids, re-anchored
  copula        conditional rank preservation within welfare deciles
                (preserves the target wave's kids-given-welfare dependence
                instead of the unconditional kids rank)

Scale variants re-anchor every wave to the SAME official PIP headcount under
the variant's divisor (the level question is anchored away; the variant asks
whether the TREND decomposition is scale-dependent — Jolliffe/Tetteh-Baah's
level-sensitivity point does not apply to the anchored trend).

Output: out/p1_robustness.csv + printed country x variant table.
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

VARIANTS = {
    "baseline":      dict(es=None, c_offset=0.0),
    "offset_05":     dict(es=None, c_offset=0.05),
    "offset_10":     dict(es=None, c_offset=0.10),
    "scale_sqrt":    dict(es=lambda a, k: np.sqrt(a + k), c_offset=0.0),
    "scale_child05": dict(es=lambda a, k: a + 0.5 * k, c_offset=0.0),
    "scale_oecdmod": dict(es=lambda a, k: 1 + 0.5 * (np.maximum(a, 1) - 1)
                          + 0.3 * k, c_offset=0.0),
    "copula":        dict(es=None, c_offset=0.0, method="copula"),
}


def chained(anchored, waves, es, c_offset, method="rank", offset_mode="mult"):
    """Sum of consecutive-pair symmetric kids margins + total decline."""
    d = 0.0
    for y0, y1 in zip(waves[:-1], waves[1:]):
        r = transport.decompose(anchored[y0], anchored[y1], LINE, es=es,
                                c_offset=c_offset, method=method,
                                offset_mode=offset_mode)
        d += r["d_sym"]
    r0 = transport.decompose(anchored[waves[0]], anchored[waves[-1]], LINE,
                             es=es, c_offset=c_offset, method=method,
                             offset_mode=offset_mode)
    return d, r0["H0"] - r0["H1"]


OFFSET_GRID = [0.0, 0.10, 0.25, 0.50, 1.0]   # brief's lambda grid + break-even


def offset_curve():
    """Point 2: family-size contribution under the brief's LINEAR consumption
    offset  C_cf = C - lambda*(C/n)*(K - K_cf)  over a lambda grid. Per-country
    chained kids margin + a decline-pooled curve over clean-decline countries;
    the break-even lambda and half-life lambda are derived in
    11_make_paper_outputs from the POOLED rows. lambda=0 = full denominator
    effect; lambda=0.5 ~ half; lambda=1 ~ zero (a removed child takes their
    per-capita slot)."""
    rows = []
    for iso, cfg in runner.COUNTRIES.items():
        anchored = runner.load_anchored(iso, cfg, LINE, quiet=True)
        for lam in OFFSET_GRID:
            d, decline = chained(anchored, cfg["waves"], None, lam,
                                 offset_mode="linear")
            rows.append({"iso3": iso, "lam": lam, "d_chained": d,
                         "decline": decline,
                         "share": d / decline if abs(decline) > 1e-9 else np.nan})
    cur = pd.DataFrame(rows)
    keep = cur.loc[(cur.lam == 0.0) & (cur.decline > 0.10), "iso3"]
    agg = (cur[cur.iso3.isin(keep)].groupby("lam", as_index=False)
           .agg(d_chained=("d_chained", "sum"), decline=("decline", "sum")))
    agg["iso3"] = "POOLED"
    agg["share"] = agg.d_chained / agg.decline
    return pd.concat([cur, agg], ignore_index=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []
    base_anchor = {}      # es=None anchoring reused by offset variants
    for vname, v in VARIANTS.items():
        print(f"\n===== variant: {vname} =====")
        for iso, cfg in runner.COUNTRIES.items():
            if v["es"] is None and iso in base_anchor:
                anchored = base_anchor[iso]
            else:
                anchored = runner.load_anchored(iso, cfg, LINE, es=v["es"],
                                                quiet=True)
                if v["es"] is None:
                    base_anchor[iso] = anchored
            d, decline = chained(anchored, cfg["waves"], v["es"],
                                 v["c_offset"], v.get("method", "rank"))
            share = d / decline if abs(decline) > 1e-9 else np.nan
            rows.append({"variant": vname, "iso3": iso, "d_chained": d,
                         "decline": decline, "share": share})
            print(f"  {iso}: chained {d*100:6.2f}pp of {decline*100:5.1f}pp "
                  f"= {share*100:4.0f}%")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "p1_robustness.csv", index=False)
    piv = res.pivot(index="iso3", columns="variant", values="share")
    piv = piv[list(VARIANTS)].round(3)
    print("\nshare of chained decline by variant:")
    print(piv.to_string())
    print(f"\nresults -> out/p1_robustness.csv")

    print("\n===== offset curve (brief's linear lambda grid) =====")
    oc = offset_curve()
    oc.to_csv(OUT / "offset_curve.csv", index=False)
    pool = oc[oc.iso3 == "POOLED"].sort_values("lam")
    for _, x in pool.iterrows():
        print(f"  lambda={x.lam:.2f}: pooled share {x.share*100:4.0f}%")
    print(f"offset curve -> out/offset_curve.csv")


if __name__ == "__main__":
    main()
