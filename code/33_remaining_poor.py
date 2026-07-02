"""33_remaining_poor.py — where do the remaining (2019) $3.00/day poor live,
by the state of the fertility transition?

For the Implications section: the family-size channel is one-time per country,
but its unspent balance sits where fertility is still high. Classify every
country by its 2019 under-15 population share (WPP 2024, on disk) — the
demographic quantity closest to the paper's denominator channel — and compute
the share of the world's remaining $3.00/day poor (PIP lined-up 2019) living in
countries above each threshold. Also the Sub-Saharan Africa share from the PIP
region aggregates for reference.

Writes out/remaining_poor_fert.csv (one row per threshold + SSA row).
Run BEFORE 11_make_paper_outputs.py.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIP = ROOT / "data" / "external" / "pip"
WPP = ROOT / "data" / "external" / "wpp"
OUT = ROOT / "out"

# ---- WPP 2024: under-15 share by country, 2019 -----------------------------
print("reading WPP single-age population (2019 slice)...")
chunks = []
for ch in pd.read_csv(WPP / "WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz",
                      usecols=["ISO3_code", "Time", "AgeGrp", "PopTotal"],
                      chunksize=2_000_000):
    ch = ch[(ch.Time == 2019) & ch.ISO3_code.notna()]
    if len(ch):
        chunks.append(ch)
w = pd.concat(chunks)
# AgeGrp is single years "0".."99" + "100+"
w["age"] = pd.to_numeric(w.AgeGrp.astype(str).str.replace("+", "", regex=False))
tot = w.groupby("ISO3_code").PopTotal.sum()
u15 = w[w.age <= 14].groupby("ISO3_code").PopTotal.sum()
share_u15 = (u15 / tot).rename("u15_share")
print(f"  {len(share_u15)} countries; median u15 share {share_u15.median():.3f}")

# ---- PIP lined-up 2019: poor count by country ------------------------------
lu = pd.read_csv(PIP / "pip_300_linedup_2026-06-10.csv")
lu19 = lu[(lu.reporting_year == 2019) & (lu.reporting_level == "national")].copy()
# countries reported only at urban/rural level (e.g. ARG urban): aggregate them
have = set(lu19.country_code)
sub = lu[(lu.reporting_year == 2019) & (~lu.country_code.isin(have))]
if len(sub):
    agg = (sub.assign(poor=sub.headcount * sub.reporting_pop)
              .groupby("country_code")[["poor", "reporting_pop"]].sum())
    extra = pd.DataFrame({"country_code": agg.index,
                          "headcount": agg.poor / agg.reporting_pop,
                          "reporting_pop": agg.reporting_pop})
    lu19 = pd.concat([lu19[["country_code", "headcount", "reporting_pop"]], extra])
else:
    lu19 = lu19[["country_code", "headcount", "reporting_pop"]]
lu19["poor"] = lu19.headcount * lu19.reporting_pop
world_poor = lu19.poor.sum()
print(f"  PIP lined-up 2019: {lu19.country_code.nunique()} countries, "
      f"{world_poor/1e6:.0f}M poor (official WLD aggregate is ~838M)")

m = lu19.merge(share_u15, left_on="country_code", right_index=True, how="left")
miss = m[m.u15_share.isna() & (m.poor > 1e5)]
if len(miss):
    print("  [warn] no WPP u15 share for:", miss.country_code.tolist())
covered = m[m.u15_share.notna()]

rows = []
for thr in (0.35, 0.40, 0.42):
    sel = covered[covered.u15_share >= thr]
    rows.append({"criterion": f"u15_share>={thr:.2f}", "n_countries": len(sel),
                 "poor_M": sel.poor.sum() / 1e6,
                 "share_of_world_poor": sel.poor.sum() / world_poor})
    print(f"  u15>= {thr:.0%}: {len(sel):3d} countries, {sel.poor.sum()/1e6:6.0f}M poor "
          f"= {sel.poor.sum()/world_poor:5.1%} of remaining")

# ---- SSA share from PIP region aggregates (reference) -----------------------
grp = pd.read_csv(PIP / "pipgrp_300_2026-06-10.csv")
g19 = grp[grp.reporting_year == 2019].set_index("region_code")
ssa = g19.loc["SSF", "pop_in_poverty"] / g19.loc["WLD", "pop_in_poverty"]
rows.append({"criterion": "region==SSF", "n_countries": None,
             "poor_M": g19.loc["SSF", "pop_in_poverty"] / 1e6,
             "share_of_world_poor": ssa})
print(f"  SSA: {ssa:.1%} of remaining poor (official region aggregates)")

pd.DataFrame(rows).to_csv(OUT / "remaining_poor_fert.csv", index=False)
print(f"wrote out/remaining_poor_fert.csv")
