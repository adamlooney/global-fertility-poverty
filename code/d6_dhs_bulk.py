"""d6_dhs_bulk.py — Manifest §3: bulk-download approved DHS microdata.

Input: the Download Manager URL list exported from the user's approved project
(Downloads/urlslist_236043.txt — 1,044 HR/PR/IR Stata recode zips).

Auth: DHS_EMAIL / DHS_PASSWORD from config/secrets.env; session login at
dataset_admin/login_main.cfm (fields: Submitted=1, UserType=2, UserName, UserPass).

Layout: zips -> data/raw/_zips/dhs/; unzipped -> data/raw/dhs/{CC}{VV}/ (e.g. ET71/);
filename decode: CCTTVVDT.zip = country + recode type + version + Stata.
Resume-safe: existing valid zips are skipped. Failures logged, run continues.
Every landed file gets a manifest row. Re-run to retry failures.

Usage: python code/d6_dhs_bulk.py [urlfile]
"""

import sys
import time
import urllib.parse
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "raw" / "_zips" / "dhs"
RAW = ROOT / "data" / "raw" / "dhs"
LOG = ROOT / "logs" / "dhs_bulk_failures.txt"
ZIPS.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/126.0.0.0 Safari/537.36")
LOGIN = "https://dhsprogram.com/data/dataset_admin/login_main.cfm"
PAUSE = 2.0


def secrets() -> dict:
    out = {}
    for line in (ROOT / "config" / "secrets.env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


PROJ_ID = "236043"


def login(s: requests.Session, email: str, pw: str) -> None:
    """Login AND select the approved project — downloads 403 to HTML otherwise."""
    s.headers["User-Agent"] = UA
    s.get(LOGIN, timeout=120)
    r = s.post(LOGIN, data={"Submitted": "1", "UserType": "2",
                            "UserName": email, "UserPass": pw,
                            "submit": "Sign In"}, timeout=120)
    r.raise_for_status()
    r2 = s.post("https://dhsprogram.com/data/dataset_admin/index.cfm",
                data={"action": "getdatasets", "proj_id": PROJ_ID}, timeout=120)
    r2.raise_for_status()


def main() -> None:
    urlfile = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"C:\Users\adaml\Downloads\urlslist_236043.txt")
    urls = [u.strip() for u in urlfile.read_text().splitlines() if u.strip()]
    sec = secrets()
    s = requests.Session()
    login(s, sec["DHS_EMAIL"], sec["DHS_PASSWORD"])

    # probe with the first URL: must come back as a zip, else auth failed
    probe = s.get(urls[0], timeout=300)
    if not probe.content.startswith(b"PK"):
        print("AUTH FAILED — first URL returned HTML (login page?). "
              "Check DHS_EMAIL/DHS_PASSWORD in config/secrets.env", file=sys.stderr)
        sys.exit(2)
    print(f"auth OK; {len(urls)} files queued", flush=True)

    ok = skip = fail = 0
    failures = []
    for i, url in enumerate(urls, 1):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        fname = q.get("Filename", [f"unknown_{i}.zip"])[0]
        tag = fname[:6] if len(fname) >= 8 else fname.replace(".zip", "")
        cc_vv = fname[:2] + fname[4:6]  # CC + VV, e.g. ET71
        dest = ZIPS / fname
        if dest.exists() and dest.stat().st_size > 0 and \
                dest.open("rb").read(2) == b"PK":
            skip += 1
            continue
        try:
            r = s.get(url, timeout=1800)
            if not r.content.startswith(b"PK"):
                raise RuntimeError(f"non-zip response ({len(r.content)} bytes)")
            dest.write_bytes(r.content)
            out = RAW / cc_vv
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest) as z:
                z.extractall(out)
                n = len(z.namelist())
            add_row(fname[:2], "DHS", fname[2:4] + fname[4:6], dest, url,
                    "registered", "landed", f"{n} files; recode {fname[2:4]}")
            ok += 1
            if ok % 25 == 0:
                print(f"[{i}/{len(urls)}] ok={ok} skip={skip} fail={fail}",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            fail += 1
            failures.append(f"{fname}\t{e}")
            print(f"  FAIL {fname}: {e}", file=sys.stderr, flush=True)
            if fail in (5, 15):  # likely session expiry — re-login
                print("  re-logging in ...", file=sys.stderr, flush=True)
                login(s, sec["DHS_EMAIL"], sec["DHS_PASSWORD"])
        time.sleep(PAUSE)
    LOG.write_text("\n".join(failures))
    print(f"DONE: ok={ok} skip={skip} fail={fail} "
          f"(failures in logs/dhs_bulk_failures.txt)", flush=True)


if __name__ == "__main__":
    main()
