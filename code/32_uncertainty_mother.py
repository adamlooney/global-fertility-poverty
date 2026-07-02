"""32_uncertainty_mother.py — mother-level sampling uncertainty for the pooled
family-size share (the mother analogue of 14_uncertainty's sampling block).

Poisson(1) household bootstrap of the chained, pooled mother-level share over the
canonical post-1990 pair set, HOLDING the PIP anchor and the transport tie-break seed
fixed (so the only variation is household resampling, conditional on the anchor). Frames
are precomputed once per country and reweighted in memory by hhid; the tie-break rng is
reset to SEED on every leg so replicate-to-replicate variation is pure sampling.

The headline uncertainty is the tie-breaking band (computed in 11_make from
p1_results_mother); this adds the (small) sampling SE/CI the abstract cites.

Usage: python code/32_uncertainty_mother.py [B]   (default B=60)
Output: out/uncertainty_mother.csv
"""
import sys
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)
OUT = _here.parent / "out"
CLEAN = _here.parent / "data" / "clean"
LINE = 3.00
SEED = 12345
METHOD = "PROB"
CLEAN_DECLINE = 0.10


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def post1990_pairs(iso, cfg):
    w = sorted(cfg["waves"])
    return [(a, b) for a, b in zip(w[:-1], w[1:])
            if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]


def reweight(df, neww):
    """Return df with weight replaced by hhid->neww, zero-weight rows dropped."""
    d = df.copy()
    d["weight"] = d.hhid.map(neww).to_numpy()
    return d[d.weight > 0]


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 60

    # precompute anchored frames per country/pair (the expensive disk+anchor work)
    cache = {}
    for iso, cfg in M.RUN.COUNTRIES.items():
        pairs = post1990_pairs(iso, cfg)
        if not pairs:
            continue
        try:
            waves = sorted(set([p[0] for p in pairs] + [p[1] for p in pairs]))
            hh = {y: M.hh_anchored(iso, y, LINE) for y in waves}
            mf = {y: M.mother_frame(iso, y, METHOD, hh[y]) for y in waves}
        except Exception as e:                                  # noqa: BLE001
            print(f"  skip {iso}: {e}"); continue
        # contributes only if its full-window decline clears the threshold
        H0 = M.pip_hc(iso, LINE, waves[0]); H1 = M.pip_hc(iso, LINE, waves[-1])
        if (H0 - H1) <= 0.05:
            continue
        cache[iso] = dict(pairs=pairs, waves=waves, hh=hh, mf=mf, decl=H0 - H1)
    print(f"  bootstrapping {len(cache)} countries: {sorted(cache)}", flush=True)

    def chained(c, rweights):
        """chained d_all + reweighted decline for one country given per-wave
        hhid->weight maps (rweights[y]); tie rng reset to SEED each leg."""
        hh = {y: reweight(c["hh"][y], rweights[y]) for y in c["waves"]}
        mf = {}
        for y in c["waves"]:
            m, u = c["mf"][y]
            mf[y] = (reweight(m, rweights[y]), u)
        d = 0.0
        for a, b in c["pairs"]:
            m0, u0 = mf[a]; m1, u1 = mf[b]
            f = M.leg(hh[a], m0, m1, u0, LINE, np.random.default_rng(SEED), "random")
            r = M.leg(hh[b], m1, m0, u1, LINE, np.random.default_rng(SEED), "random")
            d += 0.5 * ((f["H_base"] - f["H_cf"]) + (r["H_cf"] - r["H_base"]))

        def Hb(df):
            pw = df.weight * df.n_members
            return float((pw * (df.welfare_pc < LINE)).sum() / pw.sum())
        return d, Hb(hh[c["waves"][0]]) - Hb(hh[c["waves"][-1]])

    def pooled(rw_by_country):
        num = den = 0.0
        for iso, c in cache.items():
            d, decl = chained(c, rw_by_country[iso])
            if decl > CLEAN_DECLINE:
                num += d; den += decl
        return num / den if den else np.nan

    # base weights (identity map)
    base_rw = {iso: {y: dict(zip(c["hh"][y].hhid, c["hh"][y].weight))
                     for y in c["waves"]} for iso, c in cache.items()}
    point = pooled(base_rw)
    print(f"  point pooled share = {point*100:.2f}%", flush=True)

    reps = []
    for b in range(B):
        rng = np.random.default_rng(SEED + 1 + b)
        rw = {}
        for iso, c in cache.items():
            rw[iso] = {}
            for y in c["waves"]:
                ids = c["hh"][y].hhid.to_numpy()
                w = c["hh"][y].weight.to_numpy() * rng.poisson(1.0, len(ids))
                rw[iso][y] = dict(zip(ids, w))
        reps.append(pooled(rw))
        if (b + 1) % 10 == 0:
            print(f"  bootstrap {b+1}/{B}  running SE "
                  f"{np.nanstd(reps, ddof=1)*100:.3f}pp", flush=True)
    se = float(np.nanstd(reps, ddof=1))
    z = 1.96
    pd.DataFrame([dict(source="sampling (Poisson bootstrap, mother)", stat="point",
                       value=point, lo=point - z * se, hi=point + z * se, se=se,
                       note=f"B={B}, household bootstrap, anchor+tie-seed held")]
                 ).to_csv(OUT / "uncertainty_mother.csv", index=False)
    print(f"DONE sampling: {point*100:.2f}% [{(point-z*se)*100:.2f}, "
          f"{(point+z*se)*100:.2f}]  SE {se*100:.3f}pp -> out/uncertainty_mother.csv")


if __name__ == "__main__":
    main()
