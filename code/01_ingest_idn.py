"""01_ingest_idn.py — Indonesia IFLS -> harmonized household tables.

Waves: IFLS1 1993, IFLS2 1997, IFLS3 2000, IFLS4 2007(-08), IFLS5 2014(-15).
RAND panel survey, 13 provinces (~83% of population) — anchored to PIP's
SUSENAS-based national headcounts with an explicit representativeness caveat.
No household weights in the on-disk release: weight = 1 (flagged).

Welfare = household monthly consumption from the KS module:
  KS1 food (weekly recall): purchased + own-produced  -> x 52/12
  KS2 nonfood (monthly recall)                        -> x 1
  KS3 nonfood (annual recall, incl. education)        -> / 12
Kids = roster members aged 0-17 (current members only where a membership
code exists). Urban = sc05 == 1.

Output: data/clean/hh_idn_{year}.parquet + validation prints.
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "idn"
CLEAN = ROOT / "data" / "clean"

W2M, Y2M = 52.0 / 12.0, 1.0 / 12.0


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _ensure_1997() -> None:
    """IFLS2 books still sit in zips; extract the needed files once."""
    d = RAW / "ifls1997"
    need = {"hh97bk.zip": ["bk_ar1.dta", "bk_sc.dta"],
            "hh97b1.zip": ["b1_ks1.dta", "b1_ks2.dta", "b1_ks3.dta"]}
    for zname, files in need.items():
        zp = d / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                base = n.split("/")[-1].lower()
                if base in files and not (d / base).exists():
                    (d / base).write_bytes(z.read(n))
                    print(f"  [1997] extracted {base}")


_SENTINELS = {int("9" * n) for n in range(5, 13)} \
    | {int("9" * n) - 1 for n in range(5, 13)} \
    | {100_000_000}   # all-9s DK codes + the exact-1e8 topcode (IFLS1 ks3a)


def _clean(v):
    """IFLS value columns use all-9s codes for don't-know/missing."""
    v = _num(v)
    return v.where(~v.isin(_SENTINELS), np.nan)


def _ks_sum(path, hh_key, value_cols, factor):
    df = pd.read_stata(path, convert_categoricals=False)
    cols = [c for c in value_cols if c in df.columns]
    if not cols:
        raise KeyError(f"{path.name}: none of {value_cols} present "
                       f"(has {list(df.columns)})")
    v = sum(_clean(df[c]).fillna(0) for c in cols)
    return (v * factor).groupby(df[hh_key].astype(str).str.strip()).sum()


WAVES = {
    1993: {
        "dir": "ifls1993", "key": "case",
        "roster": ("bukkar2.dta", "ar09yr", None),
        "sc": ("bukksc1.dta", "sc05"),
        "ks": [("buk1ks1.dta", ["ks02rp", "ks03rp"], W2M),
               ("buk1ks2a.dta", None, 1.0), ("buk1ks2b.dta", None, 1.0),
               ("buk1ks3a.dta", None, Y2M), ("buk1ks3b.dta", None, Y2M)],
    },
    1997: {
        "dir": "ifls1997", "key": "hhid97",
        "roster": ("bk_ar1.dta", "age_97", "ar01a"),
        "sc": ("bk_sc.dta", "sc05"),
        "ks": [("b1_ks1.dta", ["ks02", "ks03"], W2M),
               ("b1_ks2.dta", ["ks06"], 1.0),
               ("b1_ks3.dta", ["ks08", "ks09a"], Y2M)],
    },
    2000: {
        "dir": "ifls2000", "key": "hhid00",
        "roster": ("bk_ar1.dta", "ar09", "ar01a"),
        "sc": ("bk_sc.dta", "sc05"),
        "ks": [("b1_ks1.dta", ["ks02", "ks03"], W2M),
               ("b1_ks2.dta", ["ks06"], 1.0),
               ("b1_ks3.dta", ["ks08", "ks09a"], Y2M)],
    },
    2007: {
        "dir": "ifls2007", "key": "hhid07",
        "roster": ("bk_ar1.dta", "ar09", "ar01a"),
        "sc": ("bk_sc.dta", "sc05"),
        "ks": [("b1_ks1.dta", ["ks02", "ks03"], W2M),
               ("b1_ks2.dta", ["ks06"], 1.0),
               ("b1_ks3.dta", ["ks08", "ks09a"], Y2M)],
    },
    2014: {
        "dir": "ifls2014", "key": "hhid14",
        "roster": ("bk_ar1.dta", "ar09", "ar01a"),
        "sc": ("bk_sc1.dta", "sc05"),
        "ks": [("b1_ks1.dta", ["ks02", "ks03"], W2M),
               ("b1_ks2.dta", ["ks06"], 1.0),
               ("b1_ks3.dta", ["ks08", "ks09a"], Y2M)],
    },
}

# AR01a membership codes counted as current household members (IFLS
# convention: 1 = current member/stayer, 2 = new member, 5 = joined)
MEMBER_CODES = {1, 2, 5}


def ingest(year: int, cfg: dict) -> pd.DataFrame:
    d = RAW / cfg["dir"]
    if year == 1997:
        _ensure_1997()
    key = cfg["key"]

    rfile, agecol, memcol = cfg["roster"]
    rr = pd.read_stata(d / rfile, convert_categoricals=False)
    rr["_hh"] = rr[key].astype(str).str.strip()
    if memcol and memcol in rr.columns:
        mem = _num(rr[memcol])
        kept = mem.isin(MEMBER_CODES)
        print(f"  [{year}] roster member filter ({memcol} in 1/2/5): "
              f"kept {kept.mean():.1%}")
        rr = rr[kept]
    rr["_age"] = _num(rr[agecol])
    rr.loc[rr._age > 120, "_age"] = np.nan       # 999 = missing
    g = rr.groupby("_hh")["_age"]
    hh = pd.DataFrame({"n_members": g.size(),
                       "n_kids": g.apply(lambda a: (a <= 17).sum()),
                       "n_kids_0_14": g.apply(lambda a: (a <= 14).sum())})

    scfile, sccol = cfg["sc"]
    sc = pd.read_stata(d / scfile, convert_categoricals=False)
    sc["_hh"] = sc[key].astype(str).str.strip()
    urb = _num(sc[sccol])
    hh = hh.merge(pd.DataFrame({"urban": (urb == 1).astype(int).values},
                               index=sc._hh),
                  left_index=True, right_index=True, how="left")

    welfare = None
    for fname, vcols, fac in cfg["ks"]:
        p = d / fname
        if not p.exists():
            print(f"  [{year}] missing {fname} (skipped)")
            continue
        if vcols is None:                         # detect ks value columns
            head = pd.read_stata(p, convert_categoricals=False, chunksize=2)
            cols = list(next(iter(head)).columns)
            import re
            vcols = [c for c in cols if re.match(r"^ks\d", c) and
                     not c.endswith(("x", "type", "_"))]
            print(f"  [{year}] {fname}: auto value cols {vcols}")
        s = _ks_sum(p, key, vcols, fac)
        welfare = s if welfare is None else welfare.add(s, fill_value=0)
    df = hh.merge(welfare.rename("welfare"), left_index=True,
                  right_index=True, how="left").reset_index(names="hhid")
    match = df.welfare.notna().mean()
    print(f"  [{year}] welfare merge rate {match:.1%}")

    df["weight"] = 1.0          # no weights in on-disk IFLS release (caveat)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    BASE7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
             "urban"]
    keep = BASE7 + [c for c in ["n_kids_0_14"] if c in df.columns]
    out = df[keep].dropna(subset=BASE7)   # NULL enriched cols never drop a hh
    out = out[(out.n_members > 0) & (out.welfare >= 0)]
    print(f"IDN {year}: {len(out):,} households (unweighted) | kids/hh "
          f"{out.n_kids.mean():.2f} | hh size {out.n_members.mean():.2f} | "
          f"urban {out.urban.mean():.2f} | mean pc exp Rp "
          f"{(out.welfare/out.n_members).mean():,.0f}/mo")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(WAVES)
    for year in only:
        try:
            out = ingest(year, WAVES[year])
            out.to_parquet(CLEAN / f"hh_idn_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"IDN {year} FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
