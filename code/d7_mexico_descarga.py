"""d7_mexico_descarga.py — Land Mexico ENIGH from INEGI Descarga-Masiva manifests.

The user's Downloads/ folder has:
  - DescargaMasiva_*.zip: INEGI downloader bundles. We do NOT run the .exe —
    each bundle's DescargaMasivaOD.xml lists direct HTTPS URLs; we fetch those.
  - conjunto_de_datos_*.zip: full ENIGH table sets already downloaded by hand.

Per URL: download to data/raw/_zips/mex/{year}/, unzip data zips into
data/raw/mex/enigh{year}/ (or estacional{year}/), PDFs/docs go to .../doc/.
INEGI soft-404s (HTTP 200 + text/html) are caught by zip-magic checks.
The conjunto zips are copied to _zips and unzipped likewise. Manifest rows for all.
"""

import re
import shutil
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "Downloads"
ZIPS = ROOT / "data" / "raw" / "_zips" / "mex"
RAW = ROOT / "data" / "raw" / "mex"
ZIPS.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/126.0.0.0 Safari/537.36")


def year_and_series(url: str):
    m = re.search(r"/programas/enigh/(tradicional|nc)/(\d{4})/", url)
    if m:
        return m.group(2), m.group(1)
    return "unknown", "unknown"


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r, dest.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {url}: {e}", file=sys.stderr)
        return False
    if dest.suffix.lower() == ".zip" and dest.open("rb").read(2) != b"PK":
        print(f"  SOFT-404 (html, not zip): {url}", file=sys.stderr)
        dest.unlink()
        return False
    return True


def main() -> None:
    # 1. collect URLs from every DescargaMasiva manifest
    urls = []
    for bundle in sorted(DL.glob("DescargaMasiva_*.zip")):
        with zipfile.ZipFile(bundle) as z:
            xml = z.read("DescargaMasivaOD.xml").decode("utf-8", "replace")
        for a in ET.fromstring(xml).iter("Archivo"):
            if a.text and a.text.strip() not in urls:
                urls.append(a.text.strip())
    years = sorted({year_and_series(u)[0] for u in urls})
    print(f"{len(urls)} unique URLs from {len(list(DL.glob('DescargaMasiva_*.zip')))} "
          f"manifests; years: {years}")

    ok = fail = 0
    for url in urls:
        year, series = year_and_series(url)
        fname = url.rsplit("/", 1)[1]
        ydir = ZIPS / year
        ydir.mkdir(parents=True, exist_ok=True)
        dest = ydir / fname
        print(f"{year} {fname}")
        if not fetch(url, dest):
            fail += 1
            continue
        is_micro = "/microdatos/" in url
        out = RAW / f"enigh{year}" / ("doc" if not is_micro else
                                      fname.replace(".zip", ""))
        out.mkdir(parents=True, exist_ok=True)
        if dest.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(dest) as z:
                    z.extractall(out)
            except zipfile.BadZipFile:
                print(f"  BAD ZIP: {fname}", file=sys.stderr)
                fail += 1
                continue
        else:
            shutil.copy2(dest, out / fname)
        add_row("MEX", f"ENIGH-{series}", year, dest, url, "public", "landed",
                fname)
        ok += 1
    print(f"manifest URLs: ok={ok} fail={fail}")

    # 2. land the hand-downloaded conjunto zips
    for f in sorted(DL.glob("conjunto_de_datos_*.zip")):
        m = re.search(r"(estacional)?_?(\d{4})", f.name)
        year = m.group(2)
        tag = f"estacional{year}" if "estacional" in f.name else f"enigh{year}"
        dest = ZIPS / f.name
        if not dest.exists():
            shutil.copy2(f, dest)
        out = RAW / tag
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest) as z:
            z.extractall(out)
            n = len(z.namelist())
        add_row("MEX", "ENIGH-conjunto", year, dest,
                "manual INEGI download", "public", "landed",
                f"{f.name}; {n} entries -> {tag}/")
        print(f"landed {f.name} -> {tag}/")
    print("done")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
