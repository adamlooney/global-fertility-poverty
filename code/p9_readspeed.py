"""p9_readspeed.py — isolate the IPUMS read cost. Times pure pd.read_stata chunk
reads (no processing) and reports rows/sec; checks if pyreadstat is available.
"""
import time
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "data" / "raw" / "ipums" / "ipumsi_00001.dta.gz"
COLS = ["sample", "serial", "age", "sex", "momloc", "hhwt", "urban", "chborn"]

try:
    import pyreadstat  # noqa
    print("pyreadstat: AVAILABLE", pyreadstat.__version__)
except Exception as e:
    print("pyreadstat: NOT available ->", e)

print("\ntiming pure pd.read_stata reads (8 cols, no processing):")
t0 = time.time()
rdr = pd.read_stata(SRC, columns=COLS, chunksize=2_000_000,
                    convert_categoricals=False, compression="gzip")
for i, ch in enumerate(rdr):
    dt = time.time() - t0
    print(f"  chunk {i}: {len(ch):,} rows | cumulative {dt:.1f}s | "
          f"{(i+1)*2_000_000/dt/1000:.0f}K rows/s", flush=True)
    t0 = t0  # keep cumulative
    if i >= 3:
        break
print("done")
