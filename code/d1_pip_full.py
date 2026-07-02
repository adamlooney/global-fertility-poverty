"""d1_pip_full.py — Manifest §1: full PIP pull, all countries, dated CSVs.

Pull 1: survey-only country-year estimates at $2.15 / $3.00 / $4.20 / $8.30.
Pull 2: lined-up (fill_gaps) estimates at the same lines + pip-grp world/region aggregates.
Pull 3: survey metadata (which country-years are real surveys; welfare type) + version pin.

Everything -> data/external/pip/ as {name}_{date}.csv; manifest rows appended.
"""

import io
import json
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PIP = ROOT / "data" / "external" / "pip"
PIP.mkdir(parents=True, exist_ok=True)

BASE = "https://api.worldbank.org/pip/v1"
LINES = [2.15, 3.00, 4.20, 8.30]
TODAY = date.today().isoformat()


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "gfp/0.1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def save_csv(df: pd.DataFrame, stem: str, url: str, notes: str = "") -> None:
    path = PIP / f"{stem}_{TODAY}.csv"
    df.to_csv(path, index=False)
    add_row("ALL", "PIP", "1981-2025", path, url, "public", "landed", notes)
    print(f"  {len(df):6d} rows -> {path.name}")


def main() -> None:
    # version pin (endpoint name has changed over time; try candidates)
    ver = "unknown"
    for ep in ["versions", "pip-info", "health-check"]:
        try:
            info = json.loads(get(f"{BASE}/{ep}"))
            (PIP / f"pip_version_{TODAY}.json").write_text(json.dumps(info, indent=1))
            if isinstance(info, list) and info and "version" in info[0]:
                ver = info[0]["version"]
            elif isinstance(info, dict):
                ver = (info.get("pip_version") or info.get("version")
                       or str(info)[:80])
            break
        except Exception:  # noqa: BLE001
            continue
    print(f"PIP version: {ver}")

    for line in LINES:
        tag = f"{line:.2f}".replace(".", "")
        print(f"Pull 1: survey-only, povline {line} ...")
        df = pd.DataFrame(json.loads(get(
            f"{BASE}/pip?country=all&year=all&povline={line}&format=json")))
        save_csv(df, f"pip_{tag}_surveyonly", f"{BASE}/pip povline={line}",
                 f"PIP version {ver}")
        print(f"Pull 2: fill_gaps, povline {line} ...")
        df = pd.DataFrame(json.loads(get(
            f"{BASE}/pip?country=all&year=all&povline={line}"
            f"&fill_gaps=true&format=json")))
        save_csv(df, f"pip_{tag}_linedup", f"{BASE}/pip fill_gaps povline={line}",
                 f"PIP version {ver}")

    print("Pull 2b: pip-grp world/regional aggregates ...")
    for line in LINES:
        tag = f"{line:.2f}".replace(".", "")
        df = pd.DataFrame(json.loads(get(
            f"{BASE}/pip-grp?country=all&year=all&povline={line}"
            f"&group_by=wb&format=json")))
        save_csv(df, f"pipgrp_{tag}", f"{BASE}/pip-grp povline={line}",
                 f"PIP version {ver}")

    print("Pull 3: survey metadata aux tables ...")
    for table in ["survey_metadata", "framework", "countries", "interpolated_means"]:
        try:
            raw = get(f"{BASE}/aux?table={table}&format=csv")
            df = pd.read_csv(io.BytesIO(raw))
            save_csv(df, f"aux_{table}", f"{BASE}/aux?table={table}",
                     f"PIP version {ver}")
        except Exception as e:  # noqa: BLE001
            print(f"  aux table {table} failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
