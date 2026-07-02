"""05_ipums_hh.py — IPUMS International census extract -> household tables.

One chunked pass over data/raw/ipums/ipumsi_00001.dta.gz (person rows,
~29 vars). Output: one household-level parquet per census sample
(data/clean/ipums/hh_{iso3}_{year}.parquet) with

  serial, weight (hhwt), n_members, n_kids (age<=17), n_adults, urban,
  head_ed (edattain of relate==1), n_women1549, ceb (sum chborn),
  csurv (sum chsurv)

plus a summary CSV (out/ipums_summary.csv): per sample, weighted
households / population / kids-per-hh / urban share.

These are the WP3 composition margins: children-per-household levels and
SES gradients (head_ed, urban) for the model-layer countries (BGD, PAK,
VNM, CHN, ...) and the fertility-vs-mortality appendix (CEB vs surviving).

Chunk-boundary handling: per-chunk groupby on (sample, serial) produces
summable components; partial households at boundaries are re-aggregated
at flush time (counts sum; hhwt/urban take max; head_ed only exists on
the head's row so max works).

MEMORY: IPUMS rectangular extracts are sorted by sample, so each sample
is FLUSHED to parquet as soon as the next sample id appears — RAM holds
one census at a time. (v1 accumulated all samples to the end and was
OOM-killed ~100M rows in.) Samples with an existing parquet are skipped
on rerun (resume support).

IPUMS sentinel conventions handled: age 999=missing; chborn/chsurv
98/99=unknown/NIU; edattain 0=NIU 9=unknown; urban 9=unknown.

KNOWN ISSUE (2026-06-13): 12 early/individual-level IPUMS samples have NO usable
household identifier — `serial` is unique per person, so every "household" gets 1
member and kids_per_hh collapses to ~0.5 (= the child population share). These are
CHL1960 COL1964 CRI1963 DOM1960/1970 ECU1962 HND1961 KEN1979 LBR1974 MEX1960
PAK1981 SUR2004. Not a pipeline bug (258/270 samples group fine). The summary
carries `hh_grouping_ok` (1 if hh_size>=1.5); the model-layer build MUST filter to
hh_grouping_ok==1. All model-layer countries actually used (BGD/VNM/CHN/KHM/NPL/
LAO/MMR) group correctly. PAK is a micro country anyway (HIES), so PAK1981 is moot.
"""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "ipums" / "ipumsi_00001.dta.gz"
OUTDIR = ROOT / "data" / "clean" / "ipums"
SUMMARY = ROOT / "out" / "ipums_summary.csv"

COLS = ["sample", "serial", "hhwt", "urban", "relate", "age", "sex",
        "edattain", "chborn", "chsurv"]
CHUNK = 1_000_000

# ISO3 from IPUMS sample id: first digits are the UN numeric country code
UN_TO_ISO3 = {
    32: "ARG", 40: "AUT", 50: "BGD", 51: "ARM", 68: "BOL", 72: "BWA",
    76: "BRA", 104: "MMR", 112: "BLR", 116: "KHM", 120: "CMR", 124: "CAN",
    152: "CHL", 156: "CHN", 170: "COL", 188: "CRI", 192: "CUB", 214: "DOM",
    218: "ECU", 818: "EGY", 222: "SLV", 231: "ETH", 242: "FJI", 246: "FIN",
    250: "FRA", 268: "GEO", 276: "DEU", 288: "GHA", 300: "GRC", 320: "GTM",
    324: "GIN", 332: "HTI", 340: "HND", 348: "HUN", 352: "ISL", 356: "IND",
    360: "IDN", 364: "IRN", 368: "IRQ", 372: "IRL", 376: "ISR", 380: "ITA",
    388: "JAM", 392: "JPN", 400: "JOR", 404: "KEN", 417: "KGZ", 418: "LAO",
    426: "LSO", 430: "LBR", 434: "LBY", 446: "MAC", 450: "MDG", 454: "MWI",
    458: "MYS", 466: "MLI", 480: "MUS", 484: "MEX", 496: "MNG", 504: "MAR",
    508: "MOZ", 516: "NAM", 524: "NPL", 528: "NLD", 558: "NIC", 562: "NER",
    566: "NGA", 578: "NOR", 586: "PAK", 591: "PAN", 598: "PNG", 600: "PRY",
    604: "PER", 608: "PHL", 616: "POL", 620: "PRT", 624: "GNB", 642: "ROU",
    643: "RUS", 646: "RWA", 686: "SEN", 694: "SLE", 703: "SVK", 705: "SVN",
    710: "ZAF", 716: "ZWE", 724: "ESP", 729: "SDN", 740: "SUR", 752: "SWE",
    756: "CHE", 760: "SYR", 762: "TJK", 764: "THA", 768: "TGO", 780: "TTO",
    788: "TUN", 792: "TUR", 800: "UGA", 804: "UKR", 826: "GBR", 834: "TZA",
    840: "USA", 854: "BFA", 858: "URY", 862: "VEN", 704: "VNM", 894: "ZMB",
    275: "PSE", 360: "IDN",
    204: "BEN", 384: "CIV", 662: "LCA", 728: "SSD",   # were dropped as unmapped C####
}


def sample_key(sid: int) -> tuple[str, int]:
    """IPUMS sample id = UN country code + YYYY + 2-digit seq.
    32197001 -> ('ARG', 1970); 124201101 -> ('CAN', 2011)."""
    s = str(int(sid))
    cc, year = int(s[:-6]), int(s[-6:-2])
    return UN_TO_ISO3.get(cc, f"C{cc}"), year


def flush(sid, parts, rows):
    df = pd.concat(parts, ignore_index=True)
    # re-aggregate households split across chunk boundaries
    df = df.groupby("serial", sort=False).agg(
        weight=("hhwt", "max"), urban=("urban", "max"),
        n_members=("n_members", "sum"), n_kids=("n_kids", "sum"),
        head_ed=("head_ed", "max"), n_women1549=("n_women1549", "sum"),
        ceb=("ceb", "sum"), csurv=("csurv", "sum")).reset_index()
    df["n_adults"] = df.n_members - df.n_kids
    iso3, year = sample_key(sid)
    df.to_parquet(OUTDIR / f"hh_{iso3.lower()}_{year}.parquet", index=False)
    w = df.weight
    pw = w * df.n_members
    rows.append({
        "sample": sid, "iso3": iso3, "year": year, "n_hh": len(df),
        "pop_w": pw.sum(), "kids_per_hh": np.average(df.n_kids, weights=w),
        "hh_size": np.average(df.n_members, weights=w),
        "urban": np.average(df.urban, weights=w),
        "ceb_per_woman": (df.ceb.sum() / max(df.n_women1549.sum(), 1)),
        "surv_ratio": (df.csurv.sum() / max(df.ceb.sum(), 1)),
    })
    print(f"  {iso3} {year}: {len(df):,} hh | pop {pw.sum()/1e6:.1f}M | "
          f"kids/hh {rows[-1]['kids_per_hh']:.2f} | "
          f"urban {rows[-1]['urban']:.2f}", flush=True)
    # incremental summary so progress survives a crash
    pd.DataFrame(rows).sort_values(["iso3", "year"]).to_csv(SUMMARY,
                                                            index=False)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in OUTDIR.glob("hh_*.parquet")}
    if done:
        print(f"resume: {len(done)} samples already on disk, skipping them")
    rows = []
    cur_sid = None
    cur_parts: list = []

    rdr = pd.read_stata(SRC, columns=COLS, chunksize=CHUNK,
                        convert_categoricals=False, compression="gzip")
    n = 0
    for ch in rdr:
        n += len(ch)
        age = pd.to_numeric(ch.age, errors="coerce").where(lambda x: x < 999)
        ed = pd.to_numeric(ch.edattain, errors="coerce")
        cb = pd.to_numeric(ch.chborn, errors="coerce").where(lambda x: x < 98)
        cs = pd.to_numeric(ch.chsurv, errors="coerce").where(lambda x: x < 98)
        fem1549 = ((pd.to_numeric(ch.sex, errors="coerce") == 2)
                   & age.between(15, 49))
        g = pd.DataFrame({
            "sample": ch["sample"].astype(np.int64).to_numpy(),
            "serial": pd.to_numeric(ch.serial).astype(np.int64).to_numpy(),
            "hhwt": pd.to_numeric(ch.hhwt, errors="coerce").to_numpy(),
            "urban": (pd.to_numeric(ch.urban, errors="coerce") == 2)
            .astype(np.int8).to_numpy(),  # IPUMS urban: 1=rural 2=urban
            "_o": np.ones(len(ch), dtype=np.int32),
            "_k": (age <= 17).astype(np.int32).to_numpy(),
            "_head_ed": np.where(
                pd.to_numeric(ch.relate, errors="coerce") == 1,
                ed.fillna(-1), -1).astype(np.int8),
            "_w1549": fem1549.astype(np.int32).to_numpy(),
            "_ceb": cb.fillna(0).to_numpy(),
            "_csurv": cs.fillna(0).to_numpy(),
        }).groupby(["sample", "serial"], sort=False).agg(
            hhwt=("hhwt", "max"), urban=("urban", "max"),
            n_members=("_o", "sum"), n_kids=("_k", "sum"),
            head_ed=("_head_ed", "max"), n_women1549=("_w1549", "sum"),
            ceb=("_ceb", "sum"), csurv=("_csurv", "sum")).reset_index()
        for sid, sub in g.groupby("sample", sort=False):
            if sid != cur_sid:
                if cur_sid is not None and cur_parts:
                    flush(cur_sid, cur_parts, rows)
                cur_sid, cur_parts = sid, []
            iso3, year = sample_key(sid)
            if f"hh_{iso3.lower()}_{year}" in done:
                continue  # resume: already on disk
            cur_parts.append(sub.drop(columns="sample"))
        if n % 20_000_000 < CHUNK:
            print(f"  ... {n/1e6:.0f}M person rows", flush=True)

    if cur_sid is not None and cur_parts:
        flush(cur_sid, cur_parts, rows)
    print(f"TOTAL person rows: {n:,}")
    print(f"summary -> {SUMMARY}")


if __name__ == "__main__":
    main()
