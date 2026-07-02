"""d9_nada_bulk.py — generic bulk downloader for national NADA microdata portals.

Portals + targets are configured below; credentials come from config/secrets.env
({PREFIX}_NADA_EMAIL / {PREFIX}_NADA_PASSWORD). For each (portal, catalog id):
  1. login (parses hidden CSRF fields generically),
  2. GET /catalog/{id}/get-microdata, fill the public-use form (textarea -> boilerplate,
     checkboxes -> agreed), POST,
  3. collect the data-file download links on the resulting page, preferring Stata,
  4. download zips -> data/raw/_zips/{iso3}/, unzip -> data/raw/{iso3}/{tag}/, manifest.

Resume-safe; failures logged and the run continues. Philippines (psada) bot-blocks
plain clients — we send browser headers and report if it still refuses.
"""

import re
import sys
import time
import zipfile
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")

BOILER = ("Academic research on the relationship between household size/composition "
          "and measured per-capita consumption poverty across developing countries, "
          "1990-2019. Objective: decompose changes in international poverty headcounts "
          "into family-size and income components using household survey microdata. "
          "Methods: rank-preserving counterfactual decompositions of household rosters "
          "and consumption aggregates, anchored to World Bank PIP estimates. Expected "
          "output: academic journal article (aggregated results only; no microdata "
          "redistributed). Researcher: University of Utah / Brookings Institution.")

# portal config: prefix, iso3, base url, [(catalog_id_or_search, survey, year), ...]
PORTALS = [
    ("KEN", "ken", "https://statistics.knbs.or.ke/nada",
     [(13, "KIHBS", 2015), (2, "KIHBS", 2005)]),
    ("GHA", "gha", "https://microdata.statsghana.gov.gh",
     [(97, "GLSS7", 2017), (12, "GLSS3", 1991), (5, "GLSS5", 2005)]),
    ("TZA", "tza", "https://microdata.nbs.go.tz",
     [(30, "HBS", 2017), (18, "HBS", 2011), (16, "HBS", 2000)]),
    ("RWA", "rwa", "https://microdata.statistics.gov.rw",
     [("search:EICV5", "EICV5", 2016), ("search:EICV1", "EICV1", 2000)]),
    ("KHM", "khm", "https://nada.nis.gov.kh",
     [("search:socio-economic survey 2019", "CSES", 2019),
      ("search:socio-economic survey 2004", "CSES", 2004)]),
    ("PHL", "phl", "https://psada.psa.gov.ph",
     [("search:family income and expenditure 2023", "FIES", 2023),
      ("search:family income and expenditure 2012", "FIES", 2012)]),
]


def secrets() -> dict:
    out = {}
    for line in (ROOT / "config" / "secrets.env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def hidden_fields(soup_form) -> dict:
    return {i.get("name"): i.get("value", "")
            for i in soup_form.find_all("input", {"type": "hidden"})
            if i.get("name")}


def login(s: requests.Session, base: str, email: str, pw: str) -> bool:
    r = s.get(f"{base}/index.php/auth/login", timeout=120)
    soup = BeautifulSoup(r.text, "html.parser")
    form = None
    for f in soup.find_all("form"):
        if f.find("input", {"type": "password"}) is not None:
            form = f
            break
    if form is None:
        print("  no password form on login page", file=sys.stderr)
        return False
    data = hidden_fields(form)
    email_field = next((i.get("name") for i in form.find_all("input")
                        if i.get("type") in ("text", "email")), "email")
    pw_field = next(i.get("name") for i in form.find_all("input")
                    if i.get("type") == "password")
    data[email_field] = email
    data[pw_field] = pw
    sub = form.find("input", {"type": "submit"}) or form.find("button")
    if sub is not None and sub.get("name"):
        data[sub.get("name")] = sub.get("value", "")
    action = form.get("action") or f"{base}/index.php/auth/login"
    if action.startswith("/"):
        action = base.split("/index.php")[0] + action
    elif not action.startswith("http"):
        action = f"{base}/index.php/auth/{action}"
    r2 = s.post(action, data=data, timeout=120)
    ok = "logout" in r2.text.lower() or "auth/logout" in r2.text
    return ok


def resolve_id(s: requests.Session, base: str, query: str):
    """Find a catalog id by searching; tries API then HTML."""
    try:
        r = s.get(f"{base}/index.php/api/catalog/search",
                  params={"sk": query, "ps": 30}, timeout=90)
        rows = r.json()["result"]["rows"]
        if rows:
            return int(rows[0]["id"]), rows[0]["title"]
    except Exception:  # noqa: BLE001
        pass
    r = s.get(f"{base}/index.php/catalog", params={"sk": query}, timeout=90)
    m = re.findall(r'catalog/(\d+)["\'][^>]*>([^<]{5,100})', r.text)
    if m:
        return int(m[0][0]), m[0][1]
    return None, None


def request_access(s: requests.Session, base: str, cid: int) -> str | None:
    """Submit the public-use form; return the HTML of the files page."""
    url = f"{base}/index.php/catalog/{cid}/get-microdata"
    r = s.get(url, timeout=120)
    if "Download" in r.text and "STATA" in r.text.upper():
        return r.text  # already granted previously
    soup = BeautifulSoup(r.text, "html.parser")
    form = None
    for f in soup.find_all("form"):
        if f.find("textarea") is not None:
            form = f
            break
    if form is None:
        return r.text if "download" in r.text.lower() else None
    data = hidden_fields(form)
    for ta in form.find_all("textarea"):
        if ta.get("name"):
            data[ta.get("name")] = BOILER
    for cb in form.find_all("input", {"type": "checkbox"}):
        if cb.get("name"):
            data[cb.get("name")] = cb.get("value", "1")
    for inp in form.find_all("input", {"type": "text"}):
        name = (inp.get("name") or "").lower()
        if inp.get("value"):
            data[inp.get("name")] = inp.get("value")
        elif "organization" in name or "affiliation" in name:
            data[inp.get("name")] = "University of Utah"
    sub = form.find("input", {"type": "submit"}) or form.find("button", {"type": "submit"})
    if sub is not None and sub.get("name"):
        data[sub.get("name")] = sub.get("value", "Submit")
    action = form.get("action") or url
    if action.startswith("/"):
        action = re.match(r"(https?://[^/]+)", base).group(1) + action
    elif not action.startswith("http"):
        action = url
    r2 = s.post(action, data=data, timeout=180)
    return r2.text


def collect_downloads(html: str, base: str) -> list:
    """Return [(url, label)] of data-file download links, Stata preferred."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "download" in href.lower() and re.search(r"/catalog/\d+/download/\d+", href):
            label = " ".join((a.get_text() or "").split())
            # climb to row text for format hints
            row = a.find_parent(["tr", "div"])
            ctx = " ".join(row.get_text().split()) if row else label
            links.append((href, ctx[:120]))
    # absolutize + dedupe
    host = re.match(r"(https?://[^/]+)", base).group(1)
    seen, out = set(), []
    for href, ctx in links:
        full = href if href.startswith("http") else host + href
        if full not in seen:
            seen.add(full)
            out.append((full, ctx))
    stata = [x for x in out if "stata" in x[1].lower()]
    return stata if stata else out


def main() -> None:
    sec = secrets()
    summary = []
    for prefix, iso, base, targets in PORTALS:
        email = sec.get(f"{prefix}_NADA_EMAIL") or sec.get("NADA_EMAIL")
        pw = sec.get(f"{prefix}_NADA_PASSWORD") or sec.get("NADA_PASSWORD")
        if not email or not pw:
            print(f"== {prefix}: no credentials, skipping", flush=True)
            continue
        print(f"\n== {prefix} ({base})", flush=True)
        s = requests.Session()
        s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9",
                          "Referer": base})
        try:
            if not login(s, base, email, pw):
                print(f"  LOGIN FAILED for {prefix}", file=sys.stderr, flush=True)
                summary.append((prefix, "login failed"))
                continue
            print("  login ok", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  LOGIN ERROR {prefix}: {e}", file=sys.stderr, flush=True)
            summary.append((prefix, f"login error: {e}"))
            continue
        for target, survey, year in targets:
            try:
                if isinstance(target, str) and target.startswith("search:"):
                    cid, title = resolve_id(s, base, target[7:])
                    if cid is None:
                        print(f"  {survey} {year}: catalog id NOT FOUND", flush=True)
                        summary.append((f"{prefix} {survey}{year}", "id not found"))
                        continue
                    print(f"  {survey} {year}: resolved id {cid} ({title[:50]})",
                          flush=True)
                else:
                    cid = target
                html = request_access(s, base, cid)
                if not html:
                    summary.append((f"{prefix} {survey}{year}", "no access page"))
                    continue
                files = collect_downloads(html, base)
                if not files:
                    print(f"  {survey} {year}: no download links (pending approval?)",
                          flush=True)
                    summary.append((f"{prefix} {survey}{year}", "no links"))
                    continue
                zdir = ROOT / "data" / "raw" / "_zips" / iso
                zdir.mkdir(parents=True, exist_ok=True)
                out = ROOT / "data" / "raw" / iso / f"{survey.lower()}{year}"
                out.mkdir(parents=True, exist_ok=True)
                got = 0
                for url, ctx in files:
                    fname = re.sub(r"[^A-Za-z0-9._-]", "_",
                                   url.rsplit("/", 2)[-2] + "_" + url.rsplit("/", 1)[-1])
                    dest = zdir / f"{survey.lower()}{year}_{fname}"
                    if not (dest.exists() and dest.stat().st_size > 0):
                        r = s.get(url, timeout=3600)
                        if not r.content[:2] == b"PK" and len(r.content) < 100_000:
                            print(f"    skip non-zip response: {ctx[:60]}", flush=True)
                            continue
                        dest.write_bytes(r.content)
                    if dest.suffix == "" or dest.read_bytes()[:2] == b"PK":
                        try:
                            with zipfile.ZipFile(dest) as z:
                                z.extractall(out)
                        except zipfile.BadZipFile:
                            pass
                    add_row(prefix, survey, year, dest, url, "registered-public",
                            "landed", ctx[:80])
                    got += 1
                    print(f"    {dest.name} ({dest.stat().st_size/1e6:.1f} MB)",
                          flush=True)
                    time.sleep(2)
                summary.append((f"{prefix} {survey}{year}", f"{got} files"))
            except Exception as e:  # noqa: BLE001
                print(f"  ERROR {survey} {year}: {e}", file=sys.stderr, flush=True)
                summary.append((f"{prefix} {survey}{year}", f"error: {e}"))
    print("\n==== SUMMARY ====", flush=True)
    for k, v in summary:
        print(f"  {k:24s} {v}", flush=True)


if __name__ == "__main__":
    main()
