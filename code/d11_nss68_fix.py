"""d11_nss68_fix.py — targeted re-extraction of the NSS 68 Nesstar blocks.

The NSS 68 Type-1 container (4.65 GB) defeats nesstar-converter twice over:
(1) >4 GB resource-index offsets are 48-bit (patched in d10); (2) several
char/float columns store their payload TWICE back-to-back (size = 2 x
width x nrecs), which the converter's width inference (size // nrecs)
turns into glued value pairs. Verified: the first half of a doubled HHID
payload is a natural person-level sequence; second half is a repeat.

Fix: read each needed column with its DDI-declared width over nrecs
records, taking the first half when the payload is doubled. Only the three
blocks the ingest needs are extracted: household chars level 2 (HH_Size),
level 3 (MPCE_URP/MRP), person block 4 (Age).

Output: data/raw/ind/nss68/extracted_fixed/{level2,level3,person}.parquet
"""

import struct
from pathlib import Path

import numpy as np
import pandas as pd
import nesstar_converter as nc

ROOT = Path(__file__).resolve().parents[1]
N68 = ROOT / "data" / "raw" / "ind" / "nss68"
OUT = N68 / "extracted_fixed"


def _u48(data, o):
    return (struct.unpack_from("<I", data, o)[0]
            | (struct.unpack_from("<H", data, o + 4)[0] << 32))


def _patched_index(data):
    io = _u48(data, nc.RESOURCE_INDEX_OFFSET_FIELD)
    if io <= 0 or io + 4 > len(data):
        return {}
    cnt = struct.unpack_from("<I", data, io)[0]
    rs = nc.RESOURCE_INDEX_RECORD_SIZE
    if cnt <= 0 or io + 4 + cnt * rs > len(data):
        return {}
    out = {}
    for i in range(cnt):
        off = io + 4 + i * rs
        rid = struct.unpack_from("<I", data, off)[0]
        to = _u48(data, off + 4)
        ln = struct.unpack_from("<I", data, off + 10)[0]
        if to < len(data) and to + ln <= len(data):
            out[rid] = {"record_id": rid, "target_offset": to, "length": ln}
    return out


nc._parse_resource_index = _patched_index

BLOCKS = {  # block-name fragment (lowercased match) -> (out name, columns)
    "block 3 -  level 2":
        ("level2", ["HHID", "HH_Size", "Sector", "MLT", "Combined_multiplier"]),
    "block 3 - level 3":
        ("level3", ["HHID", "MPCE_URP", "MPCE_MRP", "Sector",
                    "Combined_multiplier"]),
    "demographic and other particulars":
        ("person", ["HHID", "Person_sr_no", "Age", "Sector",
                    "Relation", "Sex"]),
}


def read_column(data, entry, var_spec, nrecs):
    """Read one column honoring declared width; un-double the payload."""
    start, size = entry["start"], entry["size"]
    pay = data[start:start + size]
    declared_w = entry.get("width_value") or var_spec.get("width") or 0
    fmt = entry["value_format_code"]
    compact = nc._compact_payload_size(fmt, nrecs)

    if var_spec.get("type") == "numeric" and compact:
        if size == 2 * compact:           # doubled numeric payload
            pay = pay[:compact]
        if len(pay) == compact:
            return nc._decode_compact_numeric_column(
                pay, fmt, nrecs, dcml=var_spec.get("dcml", 0),
                additive_offset=entry.get("value_offset_i64", 0),
                apply_additive_offset=entry["mode_code"] == 5)
    # character path (also numeric stored as text)
    w = declared_w
    if w and size == 2 * w * nrecs:       # doubled char payload
        pay = pay[:w * nrecs]
    elif w and size == w * nrecs:
        pass
    elif nrecs and size % nrecs == 0:     # fall back to inferred width
        w = size // nrecs
    else:
        raise ValueError(f"cannot size column: size={size} nrecs={nrecs} w={w}")
    return [pay[i * w:(i + 1) * w].decode("ascii", "replace").strip()
            for i in range(nrecs)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ddi = nc.parse_ddi(str(N68 / "data/survey0/data/ddi.xml"))
    blocks = ddi["blocks"] if "blocks" in ddi else ddi
    data = open(N68 / "data/survey0/data/nss68_consumer_expenditure_type_1.Nesstar",
                "rb").read()
    layouts = nc._parse_resource_layouts(data, blocks)
    for fid, blk in blocks.items():
        hit = next((v for k, v in BLOCKS.items() if k.lower() in
                    blk["name"].lower()), None)
        if hit is None:
            continue
        out_name, want = hit
        lay = layouts[fid]
        nrecs = blk["nrecs"]
        cols = {}
        for v in blk["ddi_vars"]:
            if v["name"] not in want:
                continue
            entry = lay["variables_by_name"].get(v["name"])
            if entry is None:
                print(f"  {out_name}: {v['name']} missing in layout")
                continue
            cols[v["name"]] = read_column(data, entry, v, nrecs)
        df = pd.DataFrame(cols)
        df.to_parquet(OUT / f"{out_name}.parquet", index=False)
        print(f"{out_name}: {len(df):,} rows | {list(df.columns)}")
        print(df.head(3).to_string())


if __name__ == "__main__":
    main()
