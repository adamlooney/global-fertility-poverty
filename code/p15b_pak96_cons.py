"""p15b_pak96_cons.py — pin down the consumption (S3) item/value/recall columns and the
weight/urban source (S8 balance sheet) for the Pakistan HIES 1996-97 ingest."""
from pathlib import Path
import pandas as pd
import pyreadstat

BASE = Path(__file__).resolve().parents[1] / "data/raw/pak/hies1996/HIES 1996-97"

print("=== S3_Consumption: ALL columns + labels ===")
d3, m3 = pyreadstat.read_sav(str(BASE / "S3_consumption/S3_Consumption.sav"),
                             metadataonly=True)
for c in m3.column_names:
    print(f"  {c:12} {m3.column_names_to_labels.get(c,'')}")
df3, _ = pyreadstat.read_sav(str(BASE / "S3_consumption/S3_Consumption.sav"))
print("head:\n", df3.head(6).to_string())
print("\nitem-code candidate distributions (digits):")
for c in df3.columns:
    if df3[c].dropna().between(1, 999999).mean() > 0.8 and df3[c].nunique() > 30:
        v = df3[c].dropna().astype(int)
        print(f"  {c}: nunique={v.nunique()} range {v.min()}-{v.max()} "
              f"digit-lengths {sorted(set(v.astype(str).str.len()))[:6]}")

print("\n=== S8_BALANCD: weight/region/prov/pcode ===")
d8, _ = pyreadstat.read_sav(str(BASE / "s8_Balance_Sheet/S8_BALANCD.sav"))
keep = [c for c in d8.columns if c.lower() in
        ("pcode", "weight", "region", "prov", "province", "hhcode")]
print("cols:", keep)
print(d8[keep].head(5).to_string())
if "region" in d8.columns:
    print("region value counts:", d8.region.value_counts().to_dict())
print("n households:", len(d8))
