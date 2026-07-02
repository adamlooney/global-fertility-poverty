"""p7_inventory.py — (1) list the variables actually in the IPUMS extract on disk
(is a mother pointer already there?), and (2) inventory which 2B countries we
already hold consumption microdata for.
"""
import gzip
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GZ = ROOT / "data" / "raw" / "ipums" / "ipumsi_00001.dta.gz"
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw"
SCAN = ROOT / "out" / "ipums_extension_scan.csv"

print("=== (1) variables in the existing IPUMS extract ===")
with gzip.open(GZ, "rb") as f:
    sr = pd.io.stata.StataReader(f)
    labels = sr.variable_labels()
vars = list(labels.keys())
print(f"{len(vars)} variables:")
for v in vars:
    print(f"   {v:14} {labels[v]}")
# flag anything that looks like a within-household family pointer / fertility
pat = re.compile(r"mom|moth|pop|fath|sploc|loc|nchild|eldch|yngch|chborn|chsurv|birth|relat|momrule|poprule", re.I)
hits = [v for v in vars if pat.search(v) or pat.search(str(labels[v]))]
print("\nfamily-link / fertility candidates:")
for v in hits:
    print(f"   *** {v:14} {labels[v]}")

print("\n=== (2) consumption microdata already on disk ===")
hh = sorted({p.stem.split("_")[1] for p in CLEAN.glob("hh_*.parquet")
             if not p.stem.startswith("hh_ipums") and len(p.stem.split("_")) >= 3})
ros = sorted({p.stem.split("_")[1] for p in CLEAN.glob("roster_*.parquet")})
print(f"ingested hh_*.parquet isos ({len(hh)}): {hh}")
print(f"ingested roster_*.parquet isos ({len(ros)}): {ros}")
rawdirs = sorted([p.name for p in RAW.iterdir() if p.is_dir()])
print(f"\ndata/raw subdirs ({len(rawdirs)}): {rawdirs}")

# cross-reference against the 2B candidate list from the scan
scan = pd.read_csv(SCAN)
b = scan[scan.group == "B_new"].copy()
b["iso_l"] = b.iso.str.lower()
print(f"\n=== (3) of the {len(b)} 2B candidates, what do we already hold? ===")
have_ingested, have_raw, have_nothing = [], [], []
for _, r in b.iterrows():
    il = r.iso_l
    if il in hh or il in ros:
        have_ingested.append(r.iso)
    elif il in [d.lower() for d in rawdirs]:
        have_raw.append(r.iso)
    else:
        have_nothing.append(r.iso)
print(f"  already INGESTED (hh/roster on disk): {have_ingested or 'none'}")
print(f"  raw on disk, not ingested:           {have_raw or 'none'}")
print(f"  nothing on disk:                      {len(have_nothing)} -> {have_nothing}")
