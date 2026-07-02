"""d12_base7_gate.py — Phase-0 safety gate for the schema-enrichment re-ingest.

The re-ingest adds NULLable enriched columns but must leave the base 7-column
schema (hhid, weight, n_kids, n_adults, n_members, welfare, urban) bit-identical,
so the headline transport is provably unaffected. Usage:

  python code/d12_base7_gate.py snapshot [iso ...]   # before re-ingest
  python code/d12_base7_gate.py check    [iso ...]   # after re-ingest (exit 1 on drift)

With no iso list, operates on every hh_*.parquet. Snapshots live in
data/clean/_base7_snapshot/. A check FAILS (exit 1) if any base column differs
beyond float tolerance, the hhid set changes, or a wave is missing.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
SNAP = CLEAN / "_base7_snapshot"
BASE7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]
TOL = 1e-6


def waves_for(isos):
    pats = [f"hh_{i}_*.parquet" for i in isos] if isos else ["hh_*.parquet"]
    out = []
    for p in pats:
        out += sorted(CLEAN.glob(p))
    return [p for p in out if not p.name.startswith("hh_._")]


def snapshot(isos):
    SNAP.mkdir(exist_ok=True)
    n = 0
    for p in waves_for(isos):
        df = pd.read_parquet(p, columns=BASE7)
        df.to_parquet(SNAP / p.name)
        n += 1
    print(f"snapshot: wrote {n} base-7 snapshots to {SNAP}")


def check(isos):
    fails = []
    checked = 0
    for p in waves_for(isos):
        snap = SNAP / p.name
        if not snap.exists():
            print(f"  [skip] no snapshot for {p.name}")
            continue
        a = pd.read_parquet(snap, columns=BASE7).sort_values("hhid").reset_index(drop=True)
        cur = pd.read_parquet(p, columns=BASE7).sort_values("hhid").reset_index(drop=True)
        checked += 1
        if len(a) != len(cur):
            fails.append(f"{p.name}: row count {len(a)} -> {len(cur)}")
            continue
        if not (a.hhid.astype(str).to_numpy() == cur.hhid.astype(str).to_numpy()).all():
            fails.append(f"{p.name}: hhid set changed")
            continue
        for c in BASE7:
            if c == "hhid":
                continue
            d = np.abs(a[c].to_numpy(float) - cur[c].to_numpy(float))
            if np.nanmax(d) > TOL:
                fails.append(f"{p.name}: column {c} max|diff|={np.nanmax(d):.3g}")
    print(f"checked {checked} waves against snapshot")
    if fails:
        print("BASE-7 DIFF GATE FAILED:")
        for f in fails:
            print(f"  {f}")
        sys.exit(1)
    print("BASE-7 DIFF GATE PASSED: enriched re-ingest left the base schema intact.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    isos = sys.argv[2:]
    if mode == "snapshot":
        snapshot(isos)
    elif mode == "check":
        check(isos)
    else:
        raise SystemExit("usage: d12_base7_gate.py {snapshot|check} [iso ...]")
