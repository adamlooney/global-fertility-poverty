"""d3_mexico_enigh.py — Manifest §7: Mexico ENIGH direct INEGI downloads.

Confirmed-scriptable waves:
  Nueva serie  2016, 2024:  enigh{y}_ns_{tabla}_csv.zip  (concentradohogar, poblacion, hogares)
  Nueva construccion 2008:  NCV_{Tabla}_2008_concil_2010_csv.zip (Concentrado, Poblacion, Hogares)

1984/1996 tradicional: filenames not exposed at stable URLs -> manual list.
Zips -> data/raw/_zips/mex/; unzipped -> data/raw/mex/enigh{year}/; manifest rows.
INEGI serves soft-404s (HTTP 200 text/html) — verify zip magic bytes after download.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "raw" / "_zips" / "mex"
RAW = ROOT / "data" / "raw" / "mex"
ZIPS.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/126.0.0.0 Safari/537.36")
BASE = "https://www.inegi.org.mx/contenidos/programas/enigh"

TARGETS = []
for y in [2016, 2024]:
    for t in ["concentradohogar", "poblacion", "hogares"]:
        TARGETS.append((y, t, f"{BASE}/nc/{y}/microdatos/enigh{y}_ns_{t}_csv.zip"))
for t in ["Concentrado", "Poblacion", "Hogares"]:
    TARGETS.append((2008, t.lower(),
                    f"{BASE}/nc/2008/microdatos/NCV_{t}_2008_concil_2010_csv.zip"))


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached {dest.name}")
        return True
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=1200) as r, dest.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    with dest.open("rb") as f:
        magic = f.read(2)
    if magic != b"PK":
        print(f"  NOT A ZIP (soft-404?): {url}", file=sys.stderr)
        dest.unlink()
        return False
    print(f"  {dest.name}: {dest.stat().st_size / 1e6:.1f} MB")
    return True


def main() -> None:
    ok = err = 0
    for year, tabla, url in TARGETS:
        print(f"ENIGH {year} {tabla}")
        zname = ZIPS / url.rsplit("/", 1)[1]
        if not download(url, zname):
            err += 1
            continue
        out = RAW / f"enigh{year}" / tabla
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zname) as z:
            z.extractall(out)
            n = len(z.namelist())
        add_row("MEX", "ENIGH", year, zname, url, "public", "landed",
                f"{tabla}; {n} files")
        ok += 1
    print(f"done: {ok} ok, {err} failed")
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
