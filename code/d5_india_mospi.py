"""d5_india_mospi.py — Manifest §4: India NSS/HCES via the MoSPI NADA API.

Auth: X-API-KEY from config/secrets.env (MOSPI_KEY). Endpoints (per mospiR):
  GET /api/datasets/{idno}/fileslist
  GET /api/fileslist/download/{idno}/{base64-filename}

MVW rounds (PLAN.md §4; NSS 55 deliberately skipped — recall-period break):
  NSS 38 (1983), NSS 43 (1987-88), NSS 50 (1993-94), NSS 61 (2004-05),
  NSS 68 (2011-12, Schedule 1.0 Type 1), HCES 2022-23, HCES 2023-24.

Takes every file except JSON_data*.zip (duplicate of CSV data, ~2x size).
Lands raw/ind/{tag}/; zips also kept in _zips/ind/; manifest rows appended.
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
ZIPS = ROOT / "data" / "raw" / "_zips" / "ind"
RAW = ROOT / "data" / "raw" / "ind"
ZIPS.mkdir(parents=True, exist_ok=True)

B = "https://microdata.gov.in/NADA/index.php/api"
KEY = [line.split("=", 1)[1].strip()
       for line in (ROOT / "config" / "secrets.env").read_text().splitlines()
       if line.startswith("MOSPI_KEY")][0]

# tag -> catalog idno (resolved 2026-06-11 via /api/catalog/search)
ROUNDS = {
    "nss38": "DDI-IND-MOSPI-NSSO-38Rnd-Sch1.0-1983",
    "nss43": "DDI-IND-MOSPI-NSSO-43Rnd-Sch1.0-1987",
    "nss50": "DDI-IND-MOSPI-NSSO-50Rnd-Sch1.0-1993-94",
    "nss61": None,   # resolved at runtime (catalog id 108)
    "nss68": "DDI-IND-MOSPI-NSSO-68Rnd-Sch1.0-July2011-June2012",
    "hces2022": None,  # catalog id 224
    "hces2023": None,  # catalog id 237
}
RUNTIME_IDS = {"nss61": "108", "hces2022": "224", "hces2023": "237"}
PAUSE = 7  # seconds between API calls (mospiR throttles to 10/min)


def api(url: str, raw: bool = False):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 Chrome/126", "X-API-KEY": KEY})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                return r.read() if raw else json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            wait = 30 * (attempt + 1)
            print(f"  retry in {wait}s: {e}", file=sys.stderr)
            time.sleep(wait)


def resolve_idnos() -> None:
    """Fill in idnos for rounds where only the numeric catalog id is known."""
    need = {tag: cid for tag, cid in RUNTIME_IDS.items() if ROUNDS[tag] is None}
    if not need:
        return
    for sk in ["consumer expenditure 61st", "Household Consumption Expenditure"]:
        d = api(f"{B}/catalog/search?sk={urllib.parse.quote(sk)}&ps=100")
        for row in d["result"]["rows"]:
            for tag, cid in need.items():
                if str(row["id"]) == cid:
                    ROUNDS[tag] = row["idno"]
        time.sleep(2)
    missing = [t for t, v in ROUNDS.items() if v is None]
    if missing:
        raise RuntimeError(f"could not resolve idno for {missing}")


def stream_download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 Chrome/126", "X-API-KEY": KEY})
    with urllib.request.urlopen(req, timeout=7200) as r, dest.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def main() -> None:
    resolve_idnos()
    print("Resolved rounds:")
    for tag, idno in ROUNDS.items():
        print(f"  {tag}: {idno}")
    for tag, idno in ROUNDS.items():
        out = RAW / tag
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {tag} ({idno})", flush=True)
        fl = api(f"{B}/datasets/{urllib.parse.quote(idno)}/fileslist")
        time.sleep(PAUSE)
        files = fl.get("files", [])

        def is_redundant(n: str) -> bool:
            ln = n.lower()
            return ln.endswith(".zip") and any(k in ln for k in
                                               ("json", "sas", "spss"))
        # only skip redundant formats when a CSV/Stata data zip exists in the round
        has_preferred = any(
            n["name"].lower().endswith(".zip") and not is_redundant(n["name"])
            and any(k in n["name"].lower() for k in ("csv", "stata", "data"))
            for n in files)
        for f in files:
            name, b64, size = f["name"], f["base64"], f.get("size", "?")
            if has_preferred and is_redundant(name):
                print(f"  skip {name} ({size}) — redundant format", flush=True)
                continue
            dest_dir = ZIPS if name.lower().endswith(".zip") else out
            dest = dest_dir / name
            if dest.exists() and dest.stat().st_size > 0:
                if name.lower().endswith(".zip"):
                    try:
                        import zipfile
                        zipfile.ZipFile(dest).infolist()
                    except Exception:  # noqa: BLE001 — truncated download
                        print(f"  re-downloading corrupt cache: {name}",
                              flush=True)
                        dest.unlink()
                if dest.exists():
                    print(f"  cached {name}", flush=True)
                    continue
            print(f"  {name} ({size}) ...", flush=True)
            stream_download(f"{B}/fileslist/download/{urllib.parse.quote(idno)}/{b64}",
                            dest)
            mb = dest.stat().st_size / 1e6
            print(f"    -> {mb:.1f} MB", flush=True)
            if mb < 0.001:
                print(f"    WARNING: empty file {name}", file=sys.stderr)
            add_row("IND", tag.upper(), idno, dest,
                    f"{B}/fileslist/download/{idno}/...", "api-key", "landed",
                    f"{name}; listed size {size}")
            time.sleep(PAUSE)
    print("\ndone — unzip CSV data zips at ingest time (raw/ stays pristine)")


if __name__ == "__main__":
    main()
