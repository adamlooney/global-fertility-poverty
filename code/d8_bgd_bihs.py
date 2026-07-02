"""d8_bgd_bihs.py — Bangladesh BIHS (IFPRI) via Harvard Dataverse API.

Official BBS HIES is unreachable (portal outage; WB delisted it). Fallback with real
consumption microdata: Bangladesh Integrated Household Survey — rural-representative,
3 rounds + IFPRI's harmonized pooled product. Public datasets; anonymous download.

  BIHS 2011-12      doi:10.7910/DVN/OR6MHT
  BIHS 2015         doi:10.7910/DVN/BXSYEL
  BIHS 2018-19      doi:10.7910/DVN/NXKLZJ
  BIHS Harmonized   doi:10.7910/DVN/PUK1P7

API: /api/datasets/:persistentId -> file list; /api/access/datafile/{id} -> bytes.
Lands data/raw/bgd/bihs{round}/; originals to _zips/bgd/. Caveat for the paper:
RURAL-only frame — pair with IPUMS census for urban share, or use as gradient source.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "raw" / "_zips" / "bgd"
RAW = ROOT / "data" / "raw" / "bgd"
ZIPS.mkdir(parents=True, exist_ok=True)

BASE = "https://dataverse.harvard.edu/api"
SETS = {
    "bihs2011": "doi:10.7910/DVN/OR6MHT",
    "bihs2015": "doi:10.7910/DVN/BXSYEL",
    "bihs2018": "doi:10.7910/DVN/NXKLZJ",
    "bihs_harmonized": "doi:10.7910/DVN/PUK1P7",
}
UA = {"User-Agent": "gfp-research/0.1"}


def api(url: str):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def download(file_id: int, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    url = f"{BASE}/access/datafile/{file_id}"
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=3600) as r, dest.open("wb") as f:
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                f.write(c)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"    FAIL id={file_id}: {e}", file=sys.stderr)
        if dest.exists():
            dest.unlink()
        return False


def main() -> None:
    total_ok = total_fail = 0
    for tag, doi in SETS.items():
        print(f"\n=== {tag} ({doi})", flush=True)
        meta = api(f"{BASE}/datasets/:persistentId?persistentId="
                   + urllib.parse.quote(doi))
        files = meta["data"]["latestVersion"]["files"]
        out = RAW / tag
        out.mkdir(parents=True, exist_ok=True)
        print(f"  {len(files)} files", flush=True)
        for f in files:
            df = f["dataFile"]
            fid = df["id"]
            # prefer original format for ingested tabular files
            name = df.get("originalFileName") or df["filename"]
            size = df.get("originalFileSize") or df.get("filesize", 0)
            dest = out / name
            url = f"{BASE}/access/datafile/{fid}"
            if df.get("originalFileFormat"):
                url += "?format=original"
            if dest.exists() and dest.stat().st_size > 0:
                continue
            req = urllib.request.Request(url, headers=UA)
            try:
                with urllib.request.urlopen(req, timeout=3600) as r, \
                        dest.open("wb") as fh:
                    while True:
                        c = r.read(1 << 20)
                        if not c:
                            break
                        fh.write(c)
                print(f"  {name} ({size/1e6:.1f} MB)", flush=True)
                total_ok += 1
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL {name}: {e}", file=sys.stderr, flush=True)
                if dest.exists():
                    dest.unlink()
                total_fail += 1
            time.sleep(0.5)
        add_row("BGD", "BIHS", tag.replace("bihs", ""), out,
                f"https://doi.org/{doi.replace('doi:', '')}", "public",
                "landed", f"{len(files)} files via Dataverse API; RURAL frame")
    print(f"\ndone: ok={total_ok} fail={total_fail}", flush=True)


if __name__ == "__main__":
    main()
