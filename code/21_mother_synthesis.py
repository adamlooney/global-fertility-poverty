"""
21_mother_synthesis.py — Synthesize the mother-level rollout.

Steps:
  1. Concatenate out/mother_compare_{iso}.csv (incl. egy) -> out/mother_compare.csv
  2. Build out/mother_rollout_summary.csv: one row per country at $3.00 (line==3.0,
     object=='all') with HH/PROB/EXACT shares, prob_exact_agree, and
     mean_adults_per_hh (weighted mean of n_adults per household, earliest wave).
  3. Compute share gaps (HH-PROB, HH-EXACT), whether HH overstates, gap vs
     co-residence, and median PROB-EXACT agreement.

Run: /c/ProgramData/anaconda3/python.exe code/21_mother_synthesis.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
CLEAN = os.path.join(ROOT, "data", "clean")

ISOS = ["bfa", "mli", "ner", "sen", "civ", "gha", "nga", "eth", "ken", "rwa",
        "tza", "uga", "mwi", "zaf", "idn", "ind", "chn", "pak", "mex", "per",
        "bra", "egy"]

# ---------------------------------------------------------------- step 1
frames = []
for f in sorted(glob.glob(os.path.join(OUT, "mother_compare_*.csv"))):
    frames.append(pd.read_csv(f))
allc = pd.concat(frames, ignore_index=True)
allc.to_csv(os.path.join(OUT, "mother_compare.csv"), index=False)
print(f"[1] concatenated {len(frames)} files -> out/mother_compare.csv "
      f"({len(allc)} rows, {allc['iso'].nunique()} countries)")


# ------------------------------------------------ co-residence proxy
def mean_adults_per_hh(iso):
    """Weighted mean of n_adults per household, earliest available wave."""
    fs = sorted(glob.glob(os.path.join(CLEAN, f"hh_{iso}_*.parquet")))
    if not fs:
        return np.nan, None
    yr = re.search(r"_(\d{4})\.parquet", fs[0]).group(1)
    d = pd.read_parquet(fs[0], columns=["weight", "n_adults"])
    w = d["weight"].to_numpy()
    a = d["n_adults"].to_numpy()
    return float(np.average(a, weights=w)), yr


# ---------------------------------------------------------------- step 2
rows = []
for iso in ISOS:
    sub = allc[(allc["iso"] == iso) & (allc["line"] == 3.0)
               & (allc["object"] == "all")]
    if sub.empty:
        print(f"  WARN: no $3.00/all row for {iso}")
        continue

    def share_for(method):
        r = sub[sub["method"] == method]
        return float(r["share"].iloc[0]) if len(r) else np.nan

    decline = float(sub["decline_pp"].iloc[0])
    pea = sub["prob_exact_agree"].iloc[0]
    pea = float(pea) if pd.notna(pea) else np.nan
    madults, wave = mean_adults_per_hh(iso)
    rows.append(dict(
        iso=iso,
        earliest_wave=wave,
        decline_pp=decline,
        hh_share=share_for("HH"),
        prob_share=share_for("PROB"),
        exact_share=share_for("EXACT"),   # NaN if not run
        prob_exact_agree=pea,
        mean_adults_per_hh=madults,
    ))

summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "mother_rollout_summary.csv"), index=False)
print(f"[2] wrote out/mother_rollout_summary.csv ({len(summ)} countries)")

# ---------------------------------------------------------------- step 3
summ["hh_minus_prob"] = summ["hh_share"] - summ["prob_share"]
summ["hh_minus_exact"] = summ["hh_share"] - summ["exact_share"]

n_hh = summ["hh_share"].notna().sum()
n_prob = summ["prob_share"].notna().sum()
n_exact = summ["exact_share"].notna().sum()

print("\n========== STEP 3 DIAGNOSTICS (line=$3.00, object=all) ==========")
print(f"Countries: HH={n_hh}, PROB={n_prob}, EXACT={n_exact}")

# (a) per-country gaps
print("\n(a) HH-vs-PROB and HH-vs-EXACT share gaps (share points):")
disp = summ[["iso", "hh_share", "prob_share", "exact_share",
             "hh_minus_prob", "hh_minus_exact", "mean_adults_per_hh",
             "prob_exact_agree"]].copy()
with pd.option_context("display.float_format", lambda x: f"{x:.3f}"):
    print(disp.to_string(index=False))

# (b) does HH systematically OVERstate?
g_prob = summ["hh_minus_prob"].dropna()
n_pos = (g_prob > 0).sum()
print(f"\n(b) HH vs PROB: {n_pos}/{len(g_prob)} countries HH>PROB (HH overstates).")
print(f"    median HH-PROB gap = {g_prob.median():+.4f} share pts "
      f"(mean {g_prob.mean():+.4f})")
print(f"    as % of HH share: median "
      f"{(summ['hh_minus_prob']/summ['hh_share']).dropna().median()*100:+.1f}%")
g_ex = summ["hh_minus_exact"].dropna()
if len(g_ex):
    n_pos_e = (g_ex > 0).sum()
    print(f"    HH vs EXACT ({len(g_ex)} countries): {n_pos_e}/{len(g_ex)} HH>EXACT; "
          f"median gap {g_ex.median():+.4f} share pts")
    print("      ", summ.loc[g_ex.index, ["iso", "hh_minus_exact"]]
          .to_dict("records"))

# (c) gap vs co-residence
cc = summ.dropna(subset=["hh_minus_prob", "mean_adults_per_hh"])
r = np.corrcoef(cc["mean_adults_per_hh"], cc["hh_minus_prob"])[0, 1]
# rank correlation too (robust)
from scipy.stats import spearmanr
rho, pval = spearmanr(cc["mean_adults_per_hh"], cc["hh_minus_prob"])
print(f"\n(c) gap(HH-PROB) vs mean_adults_per_hh: "
      f"Pearson r={r:+.3f}, Spearman rho={rho:+.3f} (p={pval:.3f}), n={len(cc)}")
# split high vs low co-residence
med_a = cc["mean_adults_per_hh"].median()
hi = cc[cc["mean_adults_per_hh"] >= med_a]["hh_minus_prob"].median()
lo = cc[cc["mean_adults_per_hh"] < med_a]["hh_minus_prob"].median()
print(f"    median gap: high-coresidence (adults>={med_a:.2f}) = {hi:+.4f}; "
      f"low = {lo:+.4f}")

# (d) PROB-EXACT agreement across EXACT countries / where reported
pea_all = summ["prob_exact_agree"].dropna()
print(f"\n(d) prob_exact_agree reported for {len(pea_all)} countries; "
      f"median={pea_all.median():.4f}, min={pea_all.min():.4f}, "
      f"max={pea_all.max():.4f}")
exact_iso = summ[summ["exact_share"].notna()]["iso"].tolist()
print(f"    EXACT method actually run for: {exact_iso}")
pea_exact = summ[summ["exact_share"].notna()]["prob_exact_agree"].dropna()
if len(pea_exact):
    print(f"    median PROB-EXACT agreement across EXACT-run countries = "
          f"{pea_exact.median():.4f}")

print("\nDONE.")
