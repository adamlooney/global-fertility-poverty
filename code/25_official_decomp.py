"""25_official_decomp.py — fertility's share of the OFFICIAL World Bank $3 decline,
extended back into the pre-microdata era with IPUMS census fertility.

Official WB $-a-day poverty (PIP lined-up) starts 1981; nothing earlier. So for census
years >=1981 that PREDATE a country's consumption microdata, we can still decompose the
observed official decline:
  observed decline (B->A) = PIP(B) - PIP(A)              [both official]
  fertility contribution  = Phase C margin (impose census-B fertility on micro anchor A)
  share                   = fertility / observed
A = the country's earliest consumption-micro wave (provides the welfare distribution);
B = a pre-A census year with official PIP coverage. Reliable countries only (Phase C gate).
Pre-1981 census years have NO official poverty -> counterfactual pp only (out of scope here).

Output: out/ipums_official_decomp.csv + printed table.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_s = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
R = _ilu.module_from_spec(_s); _s.loader.exec_module(R)
ROOT = _here.parent
OUT = ROOT / "out"

su = pd.read_csv(ROOT / "data" / "external" / "pip" / "pip_300_surveyonly_2026-06-10.csv")
su = su[su.reporting_level == "national"]
anc = pd.read_csv(OUT / "ipums_anchor_results.csv")
anc = anc[anc.line == 3.00]
panel = pd.read_csv(OUT / "ipums_fertility_panel.csv"); panel["iso"] = panel.iso3.str.lower()

RELIABLE = ["bra", "chn", "egy", "eth", "idn", "mex", "mwi", "per"]
PIP_MIN = 1981


def pip_H(code, yr):
    s = su[su.country_code == code]
    i = (s.reporting_year - yr).abs().idxmin()
    r = s.loc[i]
    return float(r.headcount), int(r.reporting_year), r.welfare_type


def main():
    rows = []
    for iso in RELIABLE:
        code = R.COUNTRIES[iso]["pip"]
        A = min(R.COUNTRIES[iso]["waves"])                  # earliest micro wave = anchor
        hA, yA, wA = pip_H(code, A)
        cens = panel[(panel.iso == iso) & (panel.hh_grouping_ok == 1)]
        for B in sorted(cens.year.astype(int)):
            if B >= A or B < PIP_MIN:                       # need pre-micro AND official PIP
                continue
            hB, yB, wB = pip_H(code, B)
            if abs(yB - B) > 4:                             # no PIP survey near this census
                continue
            m = anc[(anc.iso == iso) & (anc.census_year == B)]
            if not len(m):
                continue
            margin = float(m.fertility_margin_pp.iloc[0])
            obs = (hB - hA) * 100
            share = margin / obs * 100 if abs(obs) > 1e-9 else np.nan
            rows.append(dict(iso=iso, census=B, anchor=A, pip_yr_B=yB, pip_yr_A=yA,
                             H_B=hB * 100, H_A=hA * 100, observed_decline_pp=obs,
                             fertility_pp=margin, share_pct=share,
                             concept=f"{wB}->{wA}"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ipums_official_decomp.csv", index=False)
    print("=== fertility share of the OFFICIAL $3 decline, pre-micro era (IPUMS) ===")
    if len(df):
        for _, r in df.iterrows():
            tag = "" if abs(r.observed_decline_pp) >= 3 else "  (small decline, noisy)"
            print(f"  {r.iso} {r.census}->{r.anchor}: official {r.H_B:.1f}%->{r.H_A:.1f}% "
                  f"= {r.observed_decline_pp:+.1f}pp | fertility {r.fertility_pp:+.2f}pp "
                  f"= {r.share_pct:.0f}%{tag}  [{r.concept}]")
    print(f"\nsaved out/ipums_official_decomp.csv ({len(df)} rows)")
    print("NOTE: pre-1981 census years (IDN 1971/76/80, BRA 1960/70, MEX 1970) have NO "
          "official WB poverty -> counterfactual pp only (out/ipums_anchor_results.csv).")


if __name__ == "__main__":
    main()
