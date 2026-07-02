"""d0_manifest.py — manifest.csv helper: hash a landed file and append a row.

Usage as module:
    from d0_manifest import add_row
    add_row(iso3, survey, year, file_path, source_url, access_type, status, notes)

Or CLI:  python code/d0_manifest.py <iso3> <survey> <year> <file> <url> <access> [notes]
"""

import csv
import hashlib
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
HEADER = ["iso3", "survey", "year", "file", "source_url", "download_date",
          "sha256", "access_type", "status", "notes"]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def add_row(iso3: str, survey: str, year, file_path, source_url: str,
            access_type: str = "public", status: str = "landed",
            notes: str = "", today: str | None = None) -> None:
    file_path = Path(file_path)
    digest = sha256(file_path) if file_path.is_file() else ""
    rel = file_path.relative_to(ROOT) if file_path.is_absolute() else file_path
    new = not MANIFEST.exists()
    # skip exact duplicates (same file + hash)
    if MANIFEST.exists():
        with MANIFEST.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["file"] == str(rel) and r["sha256"] == digest and digest:
                    return
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        w.writerow([iso3, survey, year, str(rel), source_url,
                    today or date.today().isoformat(), digest, access_type,
                    status, notes])


if __name__ == "__main__":
    a = sys.argv[1:]
    add_row(a[0], a[1], a[2], a[3], a[4], a[5] if len(a) > 5 else "public",
            notes=a[6] if len(a) > 6 else "")
    print("added")
