"""p7b_smoketest.py — validate 05m logic on the first few chunks before the full run.
Processes ~4 chunks with the real carry-buffer, flushes closed samples, and compares
kids_per_hh to out/ipums_summary.csv (must match the household-pass within ~1%).
"""
import importlib.util as _ilu
from collections import defaultdict
from pathlib import Path

import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m05m", str(_here / "05m_ipums_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)

ROOT = _here.parent
summ = pd.read_csv(ROOT / "out" / "ipums_summary.csv").set_index(["iso3", "year"])

import time
rows, buf = [], defaultdict(M._blank)
leftover = None
done = set()
N_CHUNKS = 4
t0 = time.time()
for i, ch in enumerate(M.DF.dta_chunks(M.SRC, M.COLS, chunk_records=M.CHUNK)):
    print(f"  read chunk {i}: {len(ch):,} rows | cum {time.time()-t0:.1f}s | "
          f"{(i+1)*M.CHUNK/(time.time()-t0)/1000:.0f}K rows/s", flush=True)
    df = ch if leftover is None else pd.concat([leftover, ch], ignore_index=True)
    last = df.iloc[-1]
    tail = (df["sample"] == last["sample"]) & (df.serial == last.serial)
    leftover = df[tail].copy()
    work = df[~tail]
    M.process(work, buf)
    lead = int(leftover["sample"].iloc[0])
    for sid in sorted([s for s in buf if s < lead]):
        M.flush(sid, buf, rows, done)
    if i + 1 >= N_CHUNKS:
        break

r = pd.DataFrame(rows)
print("\n=== flushed census marginals (first chunks) ===")
print(r[["iso3", "year", "n_mothers", "kids_per_mother", "ceb_4049",
         "exact_link_rate", "kids_per_hh", "hh_grouping_ok"]].to_string(index=False))
print("\n=== kids_per_hh vs ipums_summary (household pass) ===")
for _, x in r.iterrows():
    key = (x.iso3, int(x.year))
    if key in summ.index:
        ref = summ.loc[key, "kids_per_hh"]
        print(f"  {x.iso3} {int(x.year)}: 05m {x.kids_per_hh:.3f} | "
              f"05 {ref:.3f} | diff {abs(x.kids_per_hh-ref)/ref*100:.2f}%")
