"""p15_pak96_peek.py — inspect Pakistan HIES 1996-97 .sav files to scope the ingest:
household id / weight / urban, roster age/sex/relation, and whether a pre-built household
consumption or income aggregate exists (aggr.sav / tyinc.sav / S8_BALANCD.sav)."""
import re
from pathlib import Path

import pandas as pd
import pyreadstat

BASE = Path(__file__).resolve().parents[1] / "data/raw/pak/hies1996/HIES 1996-97"
KEY = re.compile(r"id|hh|weight|wt|prov|region|urban|rural|age|sex|relat|"
                 r"cons|exp|inc|income|expend|total|pce|month|annual", re.I)
FILES = {
    "roster S2": BASE / "S2_roster/S2_roster.sav",
    "aggr (in S2)": BASE / "S2_roster/aggr.sav",
    "consumption S3": BASE / "S3_consumption/S3_Consumption.sav",
    "balance S8": BASE / "s8_Balance_Sheet/S8_BALANCD.sav",
    "tyinc": BASE / "s8_Balance_Sheet/tyinc.sav",
}
for tag, p in FILES.items():
    print(f"\n{'='*66}\n{tag}: {p.name}")
    if not p.exists():
        print("  MISSING"); continue
    try:
        df, meta = pyreadstat.read_sav(str(p), metadataonly=True)
        cols = meta.column_names
        print(f"  rows={meta.number_rows} cols={len(cols)}")
        for c in cols:
            lab = meta.column_names_to_labels.get(c, "")
            if KEY.search(c) or (lab and KEY.search(lab)):
                print(f"    {c:14} {lab}")
    except Exception as e:
        print(f"  ERR {e}")

# roster head (ages/sex/relation) + a small consumption/aggr head
print(f"\n{'='*66}\nROSTER head:")
d, _ = pyreadstat.read_sav(str(BASE / "S2_roster/S2_roster.sav"))
print(d.head(4).to_string())
print(f"\nAGGR head:")
a, _ = pyreadstat.read_sav(str(BASE / "S2_roster/aggr.sav"))
print(a.head(4).to_string())
