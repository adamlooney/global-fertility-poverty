"""p11_phaseA_check.py — validate Phase A output + surface the pieces we need.
(1) kids_per_hh vs the household pass (ipums_summary) across ALL 270 samples;
(2) the 2A inputs: census children-per-mother + link rate for the 18 micro countries
    (+ BGD), flagging low link / bad hh grouping;
(3) idea #1: completed-fertility (CEB 40-49) long-run decline for a few countries.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
pan = pd.read_csv(ROOT / "out" / "ipums_fertility_panel.csv")
summ = pd.read_csv(ROOT / "out" / "ipums_summary.csv")

# (1) cross-check kids_per_hh against the independent household pass
m = pan.merge(summ[["iso3", "year", "kids_per_hh"]], on=["iso3", "year"],
              suffixes=("", "_hhpass"))
m["diff_pct"] = (m.kids_per_hh - m.kids_per_hh_hhpass).abs() / m.kids_per_hh_hhpass * 100
print(f"(1) kids/hh vs household pass over {len(m)} samples: "
      f"median |diff| {m.diff_pct.median():.3f}% | max {m.diff_pct.max():.2f}%")

# (2) the 2A inputs
A = ["bfa", "bra", "chn", "egy", "eth", "gha", "idn", "ken", "mex", "mli",
     "mwi", "pak", "per", "rwa", "sen", "tza", "uga", "zaf", "bgd"]
sub = pan[pan.iso3.str.lower().isin(A)].copy()
sub["iso"] = sub.iso3.str.lower()
print(f"\n(2) 2A census inputs ({sub.iso.nunique()} countries, {len(sub)} censuses):")
print(sub.sort_values(["iso", "year"])[
    ["iso3", "year", "n_mothers", "kids_per_mother", "ceb_4049",
     "exact_link_rate", "hh_grouping_ok"]].to_string(index=False))
bad = sub[(sub.exact_link_rate < 0.80) | (sub.hh_grouping_ok == 0)]
print(f"\n  FLAGS (link<80% or bad hh grouping): {len(bad)}")
if len(bad):
    print(bad[["iso3", "year", "exact_link_rate", "hh_grouping_ok"]].to_string(index=False))

# (3) idea #1: completed fertility decline (CEB 40-49) for a few countries
print("\n(3) completed fertility (CEB 40-49) long-run, selected countries:")
for iso in ["BRA", "MEX", "IDN", "BGD", "ETH", "EGY"]:
    s = pan[(pan.iso3 == iso) & pan.ceb_4049.notna()].sort_values("year")
    if len(s):
        pts = "  ".join(f"{int(y)}:{c:.1f}" for y, c in zip(s.year, s.ceb_4049))
        print(f"  {iso}: {pts}")

# overall coverage
ok = pan[pan.hh_grouping_ok == 1]
print(f"\ncoverage: {pan.iso3.nunique()} countries, {len(pan)} censuses "
      f"({len(ok)} usable hh grouping); CEB present in {pan.ceb_4049.notna().sum()}; "
      f"pre-1990 censuses: {(pan.year < 1990).sum()}")
