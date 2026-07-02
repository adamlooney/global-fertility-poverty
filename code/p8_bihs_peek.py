"""p8_bihs_peek.py — inspect BIHS files to scope the Bangladesh ingest:
is there a consumption aggregate, weights, a rural flag, and a roster (age/sex/
relationship/mother link)? Prints variable names+labels (filtered to relevant) and
a couple of rows.
"""
import re
from pathlib import Path

import pandas as pd

BGD = Path(__file__).resolve().parents[1] / "data" / "raw" / "bgd"
FILES = {
    "harmonized HH 2011-15": BGD / "bihs_harmonized" / "BIHS_household_2011_15.dta",
    "harmonized child 2011-15": BGD / "bihs_harmonized" / "BIHS_child_2011_15.dta",
    "2011 roster mod_b1": BGD / "bihs2011" / "003_mod_b1_male.dta",
    "2011 mod_a": BGD / "bihs2011" / "001_mod_a_male.dta",
}
KEY = re.compile(r"exp|cons|pce|pcexp|expend|weight|wgt|wt|rural|urban|hhid|"
                 r"a01|hh_?id|size|age|sex|relat|mother|moth|momloc|dvcode|"
                 r"poor|pov|food|nonfood|total", re.I)


def peek(tag, p):
    print(f"\n{'='*70}\n{tag}: {p.name}")
    if not p.exists():
        print("  MISSING"); return
    try:
        with pd.io.stata.StataReader(str(p)) as r:
            labels = r.variable_labels()
        vars_ = list(labels.keys())
        print(f"  {len(vars_)} vars; relevant:")
        for v in vars_:
            if KEY.search(v) or KEY.search(str(labels[v])):
                print(f"    {v:18} {labels[v]}")
        df = pd.read_stata(p, convert_categoricals=False)
        print(f"  N rows = {len(df):,}")
        # show id-ish + first few cols head
        show = [v for v in vars_ if KEY.search(v) or KEY.search(str(labels[v]))][:8]
        if show:
            print(df[show].head(3).to_string(index=False))
    except Exception as e:
        print(f"  ERROR: {e}")


for tag, p in FILES.items():
    peek(tag, p)
