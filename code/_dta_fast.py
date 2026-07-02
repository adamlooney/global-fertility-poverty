"""_dta_fast.py — fast streaming reader for a (possibly gzipped) Stata .dta 117/118/119
file. pandas read_stata is ~10K rows/s on the 41GB IPUMS extract (>18h); this decodes
fixed-width numeric records directly with numpy at gzip speed (no full decompress).

Only numeric storage types are supported (the IPUMS extract is all numeric); str#/strL
raise. Yields pandas DataFrames of the requested columns.
"""
import gzip
import struct
from pathlib import Path

import numpy as np
import pandas as pd

# Stata numeric type code -> (numpy base, byte width)
_NUM = {65526: ("f8", 8), 65527: ("f4", 4), 65528: ("i4", 4),
        65529: ("i2", 2), 65530: ("i1", 1)}


def _open(src):
    src = str(src)
    return gzip.open(src, "rb") if src.endswith(".gz") else open(src, "rb")


def parse_layout(src):
    with _open(src) as f:
        buf = f.read(400_000)            # metadata for ~29 vars fits easily
    def after(t):
        i = buf.find(t.encode())
        if i < 0:
            raise ValueError(f"tag {t} not found")
        return i + len(t)
    rel = buf[after("<release>"):after("<release>") + 3].decode()
    bo = buf[after("<byteorder>"):after("<byteorder>") + 3].decode()
    en = ">" if bo == "MSF" else "<"
    K = struct.unpack(en + "H", buf[after("<K>"):after("<K>") + 2])[0]
    npos = after("<N>")
    if rel in ("118", "119"):
        N = struct.unpack(en + "Q", buf[npos:npos + 8])[0]
    else:
        N = struct.unpack(en + "I", buf[npos:npos + 4])[0]
    maps = struct.unpack(en + "14Q", buf[after("<map>"):after("<map>") + 112])
    vt = after("<variable_types>")
    types = struct.unpack(en + f"{K}H", buf[vt:vt + 2 * K])
    namelen = 129 if rel in ("118", "119") else 33
    vn = after("<varnames>")
    names = [buf[vn + i * namelen:vn + (i + 1) * namelen].split(b"\x00")[0]
             .decode("latin1") for i in range(K)]

    def fmt(t):
        if t in _NUM:
            return en + _NUM[t][0]
        raise NotImplementedError(f"non-numeric type code {t} (str#/strL) unsupported")
    rec_dtype = np.dtype({"names": list(names), "formats": [fmt(t) for t in types]})
    exp = sum(_NUM[t][1] for t in types)
    assert rec_dtype.itemsize == exp, (rec_dtype.itemsize, exp)  # must be packed
    return {"rec_dtype": rec_dtype, "data_off": maps[9], "nobs": N, "release": rel}


def _read_exact(f, nbytes, allow_short=False):
    out = []
    got = 0
    while got < nbytes:
        b = f.read(nbytes - got)
        if not b:
            if allow_short:
                break
            raise EOFError(f"short read {got}/{nbytes}")
        out.append(b)
        got += len(b)
    return b"".join(out)


def dta_chunks(src, cols, chunk_records=4_000_000, layout=None):
    """Yield DataFrames of `cols` in row order, streaming from (gzipped) .dta."""
    lay = layout or parse_layout(src)
    rd, off, N, rl = lay["rec_dtype"], lay["data_off"], lay["nobs"], lay["rec_dtype"].itemsize
    with _open(src) as f:
        _read_exact(f, off)              # discard metadata
        tag = _read_exact(f, 6)
        assert tag == b"<data>", tag
        remaining = N
        while remaining > 0:
            raw = _read_exact(f, min(chunk_records, remaining) * rl, allow_short=True)
            n = len(raw) // rl
            if n == 0:
                break
            arr = np.frombuffer(raw[:n * rl], dtype=rd)
            yield pd.DataFrame({c: arr[c] for c in cols})
            remaining -= n
