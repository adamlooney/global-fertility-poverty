"""14_uncertainty.py — point 12: three-source uncertainty for the family-size share.

Reports, and reconciles into ONE headline interval:
  (a) SAMPLING — a Poisson (weighted) bootstrap of the chained, pooled
      family-size share. The PIP anchor is HELD (it is an external administrative
      number, not estimated from the sample), so the bootstrap captures sampling
      variation in the transport conditional on the anchor. PSU/strata are not in
      the base schema; where the enriched re-ingest adds them, switch to a cluster
      bootstrap, otherwise inflate the SE by an assumed design effect (DEFF) and
      disclose it.
  (b) IDENTIFICATION — a single Manski-style min/max band from the rank-preserving
      bounds already in out/p1_results.csv (NOT added in quadrature to (a), and not
      double-counted with the cell/tiebreaker spreads).
  (c) MODEL LAYER — the calibration-jackknife band from out/global_range.csv,
      relevant to the global number only.

Combination is by interval addition (these are not independent Gaussian sources):
the headline band = point +/- z*SE(sampling), widened by the identification min/max,
and the model-layer band is reported for the global figure.

Usage: python code/14_uncertainty.py [B] [DEFF]   (defaults B=200, DEFF=1.0)
Output: out/uncertainty.csv + printed summary.
"""

import sys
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
SEED = 12345
CLEAN_DECLINE = 0.10        # countries with a well-defined share


def chained_dsym(anch, waves):
    """Stripped chained symmetric kids margin + total decline (no Manski/DR/
    bounds): the bootstrap point estimator only."""
    d = 0.0
    for y0, y1 in zip(waves[:-1], waves[1:]):
        d += transport.decompose(anch[y0], anch[y1], LINE)["d_sym"]
    # total decline from first to last wave (person-weighted headcounts)
    def H(df):
        pw = df.weight * df.n_members
        return float((pw * (df.welfare_pc < LINE)).sum() / pw.sum())
    return d, H(anch[waves[0]]) - H(anch[waves[-1]])


def poisson_reweight(anch, rng):
    """Poisson(1) weighted bootstrap: multiply each household weight by a Poisson
    count (holds the anchored welfare_pc fixed -> conditional on the PIP anchor)."""
    out = {}
    for yr, df in anch.items():
        d = df.copy()
        d["weight"] = d.weight.to_numpy() * rng.poisson(1.0, len(d))
        d = d[d.weight > 0]
        out[yr] = d
    return out


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    DEFF = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    OUT.mkdir(exist_ok=True)

    # base anchored data + point chained shares (clean-decline countries)
    base = {}
    for iso, cfg in runner.COUNTRIES.items():
        try:
            base[iso] = (runner.load_anchored(iso, cfg, LINE, quiet=True),
                         cfg["waves"])
        except Exception:  # noqa: BLE001
            continue
    # SPEEDUP (identical point): the pooled share only sums countries whose
    # decline exceeds CLEAN_DECLINE; countries far below never cross it under
    # resampling and add exactly 0 to num and den. Drop those (0.05 buffer keeps
    # borderline countries, which the per-rep decl>CLEAN_DECLINE test still
    # governs). Roughly halves per-replicate cost.
    base = {iso: bw for iso, bw in base.items()
            if chained_dsym(bw[0], bw[1])[1] > 0.05}
    print(f"  bootstrapping {len(base)} contributing countries: "
          f"{sorted(base)}")

    def pooled_share(anchset):
        num = den = 0.0
        for iso, (anch, w) in anchset.items():
            d, decl = chained_dsym(anch, w)
            if decl > CLEAN_DECLINE:
                num += d            # pooled share = sum(d_sym) / sum(decline)
                den += decl
        return num / den if den else np.nan

    # (a) SAMPLING — Poisson bootstrap of the pooled share
    point = pooled_share(base)
    reps = []
    for b in range(B):
        rng = np.random.default_rng(SEED + b)
        boot = {iso: (poisson_reweight(anch, rng), w)
                for iso, (anch, w) in base.items()}
        reps.append(pooled_share(boot))
        if (b + 1) % 25 == 0:
            print(f"  bootstrap {b+1}/{B} ... running SE "
                  f"{np.nanstd(reps, ddof=1)*100:.2f}pp")
    se = float(np.nanstd(reps, ddof=1)) * np.sqrt(DEFF)
    mc_se = se / np.sqrt(2 * (B - 1))          # Monte-Carlo SE of the SE

    # (b) IDENTIFICATION — pooled bands from p1_results, over the SAME clean-
    # decline countries the point pools. Two objects, neither double-counted:
    #   tie-break band (d_sym_lo/hi): the estimator's own sensitivity to the
    #     unidentified tie-breaking, holding rank preservation (welfare-ordered
    #     extremes). This is the identification width that pairs with the point.
    #   assumption-free Manski (full_lo/hi): any coupling consistent with the
    #     target marginal. It spans zero, which is the quantitative statement
    #     that rank preservation carries the identification — REPORTED, not added
    #     to the headline (adding it would make the band uninformative by design).
    r = pd.read_csv(OUT / "p1_results.csv")
    pr = r[r.kind == "pair"].copy()
    ch = r[r.kind == "CHAINED"].set_index("iso3")
    keep = ch.index[ch.decline > CLEAN_DECLINE]
    den = ch.loc[keep, "decline"].sum()
    prk = pr[pr.iso3.isin(keep)]

    def pooled(lo, hi):
        return (float(prk.groupby("iso3")[lo].sum().sum() / den),
                float(prk.groupby("iso3")[hi].sum().sum() / den))

    tb_lo, tb_hi = pooled("d_sym_lo", "d_sym_hi")     # tie-breaking, rank preserved
    af_lo, af_hi = pooled("full_lo", "full_hi")        # assumption-free Manski

    # (c) MODEL LAYER — calibration-jackknife band (global figure)
    gr = pd.read_csv(OUT / "global_range.csv").iloc[0]

    z = 1.96
    head_lo = point - z * se
    head_hi = point + z * se
    # headline combined = sampling widened by the rank-preserving tie-breaking
    # band (interval addition, not quadrature; the assumption-free band is a
    # separate disclosure). The tie-break band contains the sampling CI here.
    comb_lo = min(head_lo, tb_lo)
    comb_hi = max(head_hi, tb_hi)

    rows = [
        dict(source="sampling (Poisson bootstrap)", stat="point", value=point,
             lo=head_lo, hi=head_hi, se=se, note=f"B={B}, DEFF={DEFF}, MCse={mc_se:.4f}"),
        dict(source="identification (tie-breaking, rank preserved)", stat="band",
             value=point, lo=tb_lo, hi=tb_hi, se=np.nan,
             note="welfare-ordered extremes (sym_bounds)"),
        dict(source="identification (assumption-free Manski)", stat="band",
             value=point, lo=af_lo, hi=af_hi, se=np.nan,
             note="spans zero -> rank preservation carries ID (not in headline)"),
        dict(source="model layer (calib jackknife)", stat="band",
             value=float(gr.get("global_point", np.nan)),
             lo=float(gr.get("band_lo", np.nan)), hi=float(gr.get("band_hi", np.nan)),
             se=np.nan, note="global figure only"),
        dict(source="COMBINED (sampling + tie-breaking)", stat="headline",
             value=point, lo=comb_lo, hi=comb_hi, se=se,
             note="interval addition; assumption-free band reported separately"),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "uncertainty.csv", index=False)
    print("\n=== uncertainty (pooled clean-decline family-size share) ===")
    for _, x in df.iterrows():
        print(f"  {x.source:34s} [{x.lo*100:5.1f}%, {x.hi*100:5.1f}%]"
              f"{'  SE '+format(x.se*100,'.2f')+'pp' if pd.notna(x.se) else ''}")
    if DEFF == 1.0:
        print("  NOTE: DEFF=1.0 (household bootstrap). Clustered SEs require "
              "psu/strata from the enriched re-ingest, or pass a DEFF > 1.")
    print("saved out/uncertainty.csv")


if __name__ == "__main__":
    main()
