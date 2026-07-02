"""d2_peru_enaho.py — Manifest §8: Peru ENAHO microdata, direct INEI download.

MVW years (Metodologia ACTUALIZADA) and their INEI survey codes:
  2004=280, 2010=279, 2016=546, 2023=906
Modules: 34 (Sumaria — gashog2d, mieperho, weights), 02 (roster — ages).

Zips -> data/raw/_zips/per/; unzipped -> data/raw/per/enaho{year}/modulo{mm}/.
Validates that unzipped filenames mention the expected year; manifest rows added.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "raw" / "_zips" / "per"
RAW = ROOT / "data" / "raw" / "per"
ZIPS.mkdir(parents=True, exist_ok=True)

CODES = {2004: 280, 2010: 279, 2016: 546, 2023: 906}
MODULES = ["34", "02"]
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/126.0.0.0 Safari/537.36")


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached {dest.name}")
        return
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=1200) as r, dest.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  {dest.name}: {dest.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    for year, code in CODES.items():
        for mod in MODULES:
            url = (f"https://proyectos.inei.gob.pe/iinei/srienaho/descarga/"
                   f"STATA/{code}-Modulo{mod}.zip")
            zname = ZIPS / f"enaho{year}_{code}-Modulo{mod}.zip"
            print(f"ENAHO {year} modulo {mod} (code {code})")
            download(url, zname)
            out = RAW / f"enaho{year}" / f"modulo{mod}"
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zname) as z:
                names = z.namelist()
                z.extractall(out)
            # validation: a filename or folder should mention the survey year
            hit = any(str(year) in n for n in names)
            note = f"{len(names)} files; year-in-names={hit}"
            if not hit:
                print(f"  WARNING: no file name mentions {year} — check contents:"
                      f" {names[:3]}", file=sys.stderr)
            add_row("PER", "ENAHO", year, zname, url, "public", "landed",
                    f"modulo {mod}; {note}")
    print("done")


if __name__ == "__main__":
    main()
