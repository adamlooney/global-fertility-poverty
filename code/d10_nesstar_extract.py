"""d10_nesstar_extract.py — extract MoSPI .Nesstar containers to parquet.

NSS 43/50/68 and HCES 2022-23 are distributed by MoSPI only as Nesstar
Publisher bundles (proprietary NESSTART binary). nesstar-converter (PyPI,
reverse-engineered, validated cell-level against Nesstar Explorer exports)
reads them given the companion DDI XML.

Output: data/raw/ind/{round}/extracted/*.parquet (one file per block).
"""

import struct
import sys
import time
from pathlib import Path

import nesstar_converter
from nesstar_converter import convert_nesstar


def _u48le(data: bytes, offset: int) -> int:
    return (struct.unpack_from("<I", data, offset)[0]
            | (struct.unpack_from("<H", data, offset + 4)[0] << 32))


def _parse_resource_index_u48(data: bytes):
    """Patched resource-index parser: Nesstar offsets are 48-bit little-endian
    (low u32 + high u16). nesstar-converter 0.x reads only the low u32, which
    overflows for containers > 4.29 GB (e.g. NSS 68 Type 1, 4.65 GB) and
    silently degrades every block to the lossy metadata_scan path. For files
    < 4 GB the high word is zero, so this is byte-identical to upstream.
    Verified: NSS 43 parses identically; NSS 68 index lands at EOF-19594 with
    1,306 records, all offsets/lengths within file bounds."""
    if len(data) < nesstar_converter.DESCRIPTOR_TABLE_RECORD_ID_FIELD + 4:
        return {}
    index_offset = _u48le(data, nesstar_converter.RESOURCE_INDEX_OFFSET_FIELD)
    if index_offset <= 0 or index_offset + 4 > len(data):
        return {}
    record_count = struct.unpack_from("<I", data, index_offset)[0]
    records_start = index_offset + 4
    rs = nesstar_converter.RESOURCE_INDEX_RECORD_SIZE
    if record_count <= 0 or records_start + record_count * rs > len(data):
        return {}
    index = {}
    for i in range(record_count):
        off = records_start + i * rs
        record_id = struct.unpack_from("<I", data, off)[0]
        target_offset = _u48le(data, off + 4)
        length = struct.unpack_from("<I", data, off + 10)[0]
        if target_offset < len(data) and target_offset + length <= len(data):
            index[record_id] = {"record_id": record_id,
                                "target_offset": target_offset,
                                "length": length}
    return index


nesstar_converter._parse_resource_index = _parse_resource_index_u48

ROOT = Path(__file__).resolve().parents[1]
IND = ROOT / "data" / "raw" / "ind"

JOBS = [
    ("nss43",
     IND / "nss43/data/survey0/data/NSSO_43_Schedule_1_Consumer_Expenditure.Nesstar",
     IND / "nss43/data/survey0/data/ddi.xml"),
    ("nss50",
     IND / "nss50/data/survey0/data/NSSO_50_Schedule_1_Consumer_Expenditure.Nesstar",
     IND / "nss50/data/survey0/data/ddi.xml"),
    ("nss68",
     IND / "nss68/data/survey0/data/nss68_consumer_expenditure_type_1.Nesstar",
     IND / "nss68/data/survey0/data/ddi.xml"),
    ("hces2022",
     IND / "hces2022/data/DDI-IND-MOSPI-NSSO-HCES22-23.Nesstar",
     IND / "hces2022/DDI-IND-MOSPI-NSSO-HCES22-23.xml"),
]


def main() -> None:
    for tag, nes, ddi in JOBS:
        out = IND / tag / "extracted"
        if out.exists() and list(out.glob("*.parquet")):
            print(f"== {tag}: already extracted, skipping", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"== {tag}: {nes.name} ({nes.stat().st_size/1e9:.2f} GB)", flush=True)
        try:
            rep = convert_nesstar(str(nes), str(ddi), str(out),
                                  formats=["parquet"], year=tag, verbose=True)
            n = len(rep.get("blocks", rep)) if isinstance(rep, dict) else "?"
            print(f"   done in {(time.time()-t0)/60:.1f} min ({n} blocks)",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"   {tag} FAILED: {e}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
