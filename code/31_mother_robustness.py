"""31_mother_robustness.py — mother-level analogues of the identification/robustness
exhibits (07_gradient, 04_robustness, 17_concept_break), over the canonical post-1990
pair set, via the mother engine (02b, PROB linkage).

Outputs:
  gradient_by_wave_mother.csv   kids-per-MOTHER by welfare quintile (Q1-Q5 gap) + the
                                continuous slope of kids-per-mother on the household's
                                consumption rank, per wave (Vogl gradient-stability).
  gradient_slope_mother.csv     per-country slope min/max + never_reverses flag.
  fwd_rev_check_mother.csv       |d_fwd - d_rev|/mean over the long endpoint window vs
                                the chained sub-periods (the case for chaining).
  p1_robustness_mother.csv      chained family-size share per country under the per-capita
                                metric and three equivalence scales (sqrt / OECD-modified /
                                child=0.5), re-anchored per wave (the scale-trend check).
  concept_break_mother.csv      China income->consumption (cross) vs consumption (within)
                                legs + pooled consumption-only vs income-only shares.
"""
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

SCALES = {"baseline": None,
          "scale_sqrt": lambda a, k: np.sqrt(a + k),
          "scale_oecdmod": lambda a, k: 1 + 0.5 * (np.maximum(a, 1) - 1) + 0.3 * k,
          "scale_child05": lambda a, k: a + 0.5 * k}


def has_roster(iso, y):
    return (CLEAN / f"roster_{iso}_{y}.parquet").exists()


def post1990_pairs(iso, cfg):
    w = sorted(cfg["waves"])
    return [(a, b) for a, b in zip(w[:-1], w[1:])
            if (a + b) / 2 >= 1990 and has_roster(iso, a) and has_roster(iso, b)]


def quintile_kids(m, lo, hi):
    if len(m) == 0:
        return np.nan
    o = np.argsort(m.welfare_pc.to_numpy())
    w = m.weight.to_numpy()[o]; k = m.n_kids_mother.to_numpy()[o]
    cw = np.cumsum(w) / w.sum(); sel = (cw > lo) & (cw <= hi)
    return float(np.average(k[sel], weights=w[sel])) if sel.any() else np.nan


def slope_on_rank(m):
    """Weighted slope of kids-per-mother on the household consumption rank [0,1]."""
    if len(m) == 0:
        return np.nan
    o = np.argsort(m.welfare_pc.to_numpy())
    w = m.weight.to_numpy()[o].astype(float); k = m.n_kids_mother.to_numpy()[o].astype(float)
    cw = np.cumsum(w); rank = (cw - 0.5 * w) / cw[-1]; W = w.sum()
    mr = (w * rank).sum() / W; mk = (w * k).sum() / W
    var = (w * (rank - mr) ** 2).sum() / W
    return float((w * (rank - mr) * (k - mk)).sum() / W / var) if var > 0 else np.nan


def main():
    OUT.mkdir(exist_ok=True)
    grad_rows, fr_rows, scale_rows, cb_pairs = [], [], [], {}

    for iso, cfg in M.RUN.COUNTRIES.items():
        pairs = post1990_pairs(iso, cfg)
        if not pairs:
            continue
        waves = sorted(set([p[0] for p in pairs] + [p[1] for p in pairs]))

        # (A) gradient by wave on the MOTHER frame
        for y in waves:
            try:
                mfr, _ = M.mother_frame(iso, y, METHOD, M.hh_anchored(iso, y, LINE))
            except Exception:                                   # noqa: BLE001
                continue
            grad_rows.append(dict(iso3=iso, year=y,
                                  kids_q1=quintile_kids(mfr, 0.0, 0.2),
                                  kids_q5=quintile_kids(mfr, 0.8, 1.0),
                                  gap=quintile_kids(mfr, 0.0, 0.2) - quintile_kids(mfr, 0.8, 1.0),
                                  slope=slope_on_rank(mfr)))

        # (B) forward vs backward: long endpoint window vs each sub-period
        rng = np.random.default_rng(SEED)
        try:
            de = M.decompose_pair(iso, waves[0], waves[-1], LINE, METHOD, rng)
            egap = abs(de["d_fwd"] - de["d_rev"]) / max(abs(0.5 * (de["d_fwd"] + de["d_rev"])), 1e-9)
            subs = []
            for a, b in pairs:
                d = M.decompose_pair(iso, a, b, LINE, METHOD, rng)
                subs.append(abs(d["d_fwd"] - d["d_rev"]) /
                            max(abs(0.5 * (d["d_fwd"] + d["d_rev"])), 1e-9))
                if iso == "chn":
                    cb_pairs[(a, b)] = d
            fr_rows.append(dict(iso3=iso, y0=waves[0], y1=waves[-1], endpoint_gap=egap,
                                subperiod_median_gap=float(np.median(subs)),
                                subperiod_max_gap=float(np.max(subs))))
        except Exception as e:                                  # noqa: BLE001
            print(f"  fwd/rev skip {iso}: {e}")

        # (C) equivalence-scale chained share (per-capita + 3 scales)
        for vname, es in SCALES.items():
            rng = np.random.default_rng(SEED)
            try:
                d = sum(M.decompose_pair(iso, a, b, LINE, METHOD, rng, es=es)["d_all"]
                        for a, b in pairs)
                H0 = M.pip_hc(iso, LINE, waves[0]); H1 = M.pip_hc(iso, LINE, waves[-1])
                decline = H0 - H1
                scale_rows.append(dict(variant=vname, iso3=iso, d_chained=d,
                                       decline=decline,
                                       share=d / decline if abs(decline) > 1e-9 else np.nan))
            except Exception as e:                              # noqa: BLE001
                print(f"  scale skip {iso}/{vname}: {e}")

    g = pd.DataFrame(grad_rows); g.to_csv(OUT / "gradient_by_wave_mother.csv", index=False)
    fr = pd.DataFrame(fr_rows); fr.to_csv(OUT / "fwd_rev_check_mother.csv", index=False)
    gs = (g.dropna(subset=["slope"]).groupby("iso3")
          .agg(slope_min=("slope", "min"), slope_max=("slope", "max"),
               n_waves=("slope", "size")).reset_index())
    gs["never_reverses"] = gs.slope_max < 0
    gs.to_csv(OUT / "gradient_slope_mother.csv", index=False)
    sc = pd.DataFrame(scale_rows); sc.to_csv(OUT / "p1_robustness_mother.csv", index=False)

    # (D) concept break: CHN cross (1988-95) vs within (1995-2002); pooled by concept
    r = pd.read_csv(OUT / "p1_results_mother.csv")
    ch = r[r.kind == "CHAINED"].set_index("iso3")
    concept = {iso: M.welfare_concept(iso) for iso in ch.index}
    keep = ch.index[ch.decline > 0.10]

    def pooled(isos):
        s = ch.loc[[i for i in isos if i in ch.index]]
        return float(s.d_sym.sum() / s.decline.sum()) if len(s) and s.decline.sum() else np.nan
    cons = [i for i in keep if concept.get(i) == "consumption"]
    inc = [i for i in keep if concept.get(i) == "income"]
    cb = {}
    if (1988, 1995) in cb_pairs and (1995, 2002) in cb_pairs:
        x, y = cb_pairs[(1988, 1995)], cb_pairs[(1995, 2002)]
        cb = dict(chn_cross_pp=x["d_all"] * 100, chn_within_pp=y["d_all"] * 100,
                  chn_cross_share=x["d_all"] / x["decline"] if x["decline"] else np.nan,
                  chn_within_share=y["d_all"] / y["decline"] if y["decline"] else np.nan)
    cb.update(pooled_consumption=pooled(cons), pooled_income=pooled(inc),
              per_cross_pp=np.nan, per_within_pp=np.nan)
    pd.DataFrame([cb]).to_csv(OUT / "concept_break_mother.csv", index=False)

    # ---- summary ----
    npos = int((g.slope >= 0).sum())
    print(f"gradient: {npos} of {g.slope.notna().sum()} country-waves slope>=0 "
          f"(reversal); max slope {g.slope.max():+.3f}")
    print(f"fwd/rev: endpoint median {fr.endpoint_gap.median()*100:.0f}% vs "
          f"sub-period median {fr.subperiod_median_gap.median()*100:.0f}%")
    print("scales pooled share (clean-decline):")
    for v in SCALES:
        sv = sc[(sc.variant == v) & sc.iso3.isin(keep)]
        if len(sv) and sv.decline.sum():
            print(f"  {v:14} {sv.d_chained.sum()/sv.decline.sum()*100:4.0f}%  "
                  f"range {sv.share.min()*100:.0f}-{sv.share.max()*100:.0f}")
    print(f"concept: CHN cross {cb.get('chn_cross_share',float('nan'))*100:.0f}% vs "
          f"within {cb.get('chn_within_share',float('nan'))*100:.0f}%; "
          f"pooled cons {cb['pooled_consumption']*100:.0f}% inc {cb['pooled_income']*100:.0f}%")
    print("saved gradient_by_wave_mother / fwd_rev_check_mother / gradient_slope_mother /"
          " p1_robustness_mother / concept_break_mother .csv")


if __name__ == "__main__":
    main()
