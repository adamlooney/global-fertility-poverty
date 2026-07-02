"""p10_dta_layout.py — parse the IPUMS .dta header/map from the gzip stream so we can
build a fast numpy record reader (no full decompress; pd.read_stata is 10K rows/s).
Prints release, byteorder, K (nvars), N (nobs), the 14 map offsets, variable type
codes + widths, varnames, record length, and verifies data-section size.
"""
import gzip
import struct
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "data" / "raw" / "ipums" / "ipumsi_00001.dta.gz"

# Stata numeric type codes -> (numpy base, width)
NUM = {65526: ("f8", 8), 65527: ("f4", 4), 65528: ("i4", 4),
       65529: ("i2", 2), 65530: ("i1", 1)}


def width_of(code):
    if code in NUM:
        return NUM[code][1]
    if 1 <= code <= 2045:        # str#: fixed byte string
        return code
    if code == 32768:            # strL: 8-byte (v,o) reference
        return 8
    raise ValueError(f"unknown type code {code}")


with gzip.open(SRC, "rb") as f:
    buf = f.read(300_000)        # all metadata for 29 vars fits easily

def after(tag):
    return buf.find(tag.encode()) + len(tag)

release = buf[after("<release>"):after("<release>") + 3].decode()
bo = buf[after("<byteorder>"):after("<byteorder>") + 3].decode()
en = ">" if bo == "MSF" else "<"
K = struct.unpack(en + "H", buf[after("<K>"):after("<K>") + 2])[0]
npos = after("<N>")
if release in ("118", "119"):
    N = struct.unpack(en + "Q", buf[npos:npos + 8])[0]
else:
    N = struct.unpack(en + "I", buf[npos:npos + 4])[0]
maps = struct.unpack(en + "14Q", buf[after("<map>"):after("<map>") + 112])

vt = after("<variable_types>")
types = struct.unpack(en + f"{K}H", buf[vt:vt + 2 * K])
widths = [width_of(t) for t in types]
reclen = sum(widths)

namelen = 129 if release in ("118", "119") else 33
vn = after("<varnames>")
names = [buf[vn + i * namelen:vn + (i + 1) * namelen].split(b"\x00")[0].decode("latin1")
         for i in range(K)]

print(f"release={release} byteorder={bo} K(nvars)={K} N(nobs)={N:,}")
print(f"record length = {reclen} bytes")
print(f"map offsets: {maps}")
print(f"data tag offset (map[9]) = {maps[9]:,}")
data_bytes = maps[10] - maps[9]
print(f"data section bytes (map[10]-map[9]) = {data_bytes:,}")
print(f"expected = len('<data>')+N*reclen+len('</data>') = "
      f"{6 + N * reclen + 7:,}  -> match={data_bytes == 6 + N * reclen + 7}")
print("\nvar : type_code width")
for nm, t, w in zip(names, types, widths):
    print(f"  {nm:12} {t:6} {w}")
NEED = ["sample", "serial", "age", "sex", "momloc", "hhwt", "urban", "chborn"]
print("\nneeded cols present:", [nm for nm in NEED if nm in names],
      "\nMISSING:", [nm for nm in NEED if nm not in names])
