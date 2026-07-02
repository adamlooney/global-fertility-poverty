"""p8b_bihs_cons.py — can we BUILD a consumption aggregate from BIHS raw modules,
and what is the weight/domain (rural-only?) structure?"""
from pathlib import Path
import pandas as pd

BGD = Path(__file__).resolve().parents[1] / "data" / "raw" / "bgd" / "bihs2011"
for name in ["021_mod_j1_male.dta", "022_mod_j2_male.dta", "023_mod_k1_male.dta",
             "024_mod_k2_male.dta", "BIHS_FTF baseline sampling weights.dta"]:
    p = BGD / name
    print(f"\n{'='*68}\n{name}")
    if not p.exists():
        print("  MISSING"); continue
    with pd.io.stata.StataReader(str(p)) as r:
        labels = r.variable_labels()
    for v, lab in labels.items():
        print(f"   {v:16} {lab}")
    df = pd.read_stata(p, convert_categoricals=False)
    print(f"  N rows = {len(df):,}")
    print(df.head(3).to_string(index=False))
