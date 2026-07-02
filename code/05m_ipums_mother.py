"""05m_ipums_mother.py — Phase A: census MOTHER-level fertility from IPUMS.

One carry-buffer streaming pass over data/raw/ipums/ipumsi_00001.dta.gz. EXACT
child->mother linkage via the on-disk `momloc` (the mother's person-number within
the household; IPUMS sets momloc=0 when the mother is not a co-resident) — the same
pointer the US paper uses (momloc -> age_mom). No PROB, no re-pull.

Per census emits:
  data/clean/ipums/mother_marg_{iso}_{year}.parquet  — one row per linked mother:
      [urban, n_kids_mother (<=17), n_kids14_mother (<=14), weight]
  (children with momloc==0 are unlinked and held fixed; their weighted share is
   recorded in the panel, not in the marginal — this matches 02b's convention.)
and appends a row to:
  out/ipums_fertility_panel.csv — per census: kids/mother, kids14/mother,
      CEB(40-49), CEB(45-49), kids/hh, hh_size, urban share, EXACT link rate,
      unlinked-kid share, hh_grouping_ok.

Carry-buffer: the extract is sorted by (sample, serial), so a household's rows are
contiguous; we hold the trailing (sample,serial) of each chunk and prepend it to the
next so every household is processed whole (mother grouping needs the full household).
Samples flush as soon as a later sample id appears (one census in RAM at a time).

IPUMS sentinels: age 999=missing; chborn>=98 unknown/NIU; urban: 1=rural 2=urban.
Known: 12 individual-level samples have no usable household id -> hh_grouping_ok==0
(kids/hh ~ 0.5); flagged, not dropped (mother_marg comes out ~empty for them).
"""
import gzip
import importlib.util as _ilu
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_h = _ilu.spec_from_file_location("ipums_hh", str(_here / "05_ipums_hh.py"))
H = _ilu.module_from_spec(_h); _h.loader.exec_module(H)
sample_key = H.sample_key
_d = _ilu.spec_from_file_location("dta_fast", str(_here / "_dta_fast.py"))
DF = _ilu.module_from_spec(_d); _d.loader.exec_module(DF)

ROOT = _here.parent
SRC = ROOT / "data" / "raw" / "ipums" / "ipumsi_00001.dta.gz"
OUTDIR = ROOT / "data" / "clean" / "ipums"
PANEL = ROOT / "out" / "ipums_fertility_panel.csv"
COLS = ["sample", "serial", "age", "sex", "momloc", "hhwt", "urban", "chborn"]
CHUNK = 4_000_000


def _blank():
    d = defaultdict(float)
    d["mom"] = []
    return d


def process(work, buf):
    """Accumulate one chunk of COMPLETE households into per-sample buffers."""
    sid = work["sample"].astype(np.int64).to_numpy()
    serial = pd.to_numeric(work.serial).astype(np.int64).to_numpy()
    age = pd.to_numeric(work.age, errors="coerce").where(lambda x: x < 999)
    momloc = pd.to_numeric(work.momloc, errors="coerce").fillna(0).astype(np.int64)
    hhwt = pd.to_numeric(work.hhwt, errors="coerce").to_numpy()
    urban = (pd.to_numeric(work.urban, errors="coerce") == 2).astype(np.int8)
    sex = pd.to_numeric(work.sex, errors="coerce")
    chborn = pd.to_numeric(work.chborn, errors="coerce").where(lambda x: x < 98)
    is_child = (age <= 17).fillna(False).to_numpy()
    is_child14 = (age <= 14).fillna(False).to_numpy()

    df = pd.DataFrame({"sample": sid, "serial": serial, "hhwt": hhwt,
                       "urban": urban.to_numpy(), "is_child": is_child,
                       "is_child14": is_child14, "momloc": momloc.to_numpy()})

    # --- household-level aggregates (one row per (sample,serial)) ---
    hh = df.groupby(["sample", "serial"], sort=False).agg(
        hhwt=("hhwt", "max"), urban=("urban", "max"),
        n_pers=("hhwt", "size"), n_kids_hh=("is_child", "sum")).reset_index()
    hh["kw"] = hh.hhwt * hh.n_kids_hh
    hh["pw"] = hh.hhwt * hh.n_pers
    hh["uw"] = hh.hhwt * hh.urban
    hagg = hh.groupby("sample").agg(w_hh=("hhwt", "sum"), kw=("kw", "sum"),
                                    pw=("pw", "sum"), uw=("uw", "sum"),
                                    n_hh=("hhwt", "size"))

    # --- mothers: group children by (sample,serial,momloc>0) ---
    ch = df[df.is_child]
    linked = ch[ch.momloc > 0]
    moms = linked.groupby(["sample", "serial", "momloc"], sort=False).agg(
        n_kids=("is_child", "size"), n_kids14=("is_child14", "sum")).reset_index()
    moms = moms.merge(hh[["sample", "serial", "hhwt", "urban"]],
                      on=["sample", "serial"], how="left")

    # --- unlinked kids (momloc==0), weighted; + link-rate counts ---
    unl = ch[ch.momloc <= 0].groupby("sample").hhwt.sum()
    nk_tot = ch.groupby("sample").size()
    nk_link = linked.groupby("sample").size()

    # --- CEB: women 40-49 and 45-49 ---
    fem = pd.DataFrame({"sample": sid, "sex": sex.to_numpy(),
                        "age": age.to_numpy(), "chborn": chborn.to_numpy()})
    w49 = fem[(fem.sex == 2) & fem.age.between(40, 49) & fem.chborn.notna()]
    w45 = fem[(fem.sex == 2) & fem.age.between(45, 49) & fem.chborn.notna()]
    c49 = w49.groupby("sample").chborn.agg(["sum", "size"])
    c45 = w45.groupby("sample").chborn.agg(["sum", "size"])

    # --- fold into per-sample buffers ---
    for s, g in moms.groupby("sample", sort=False):
        buf[s]["mom"].append(g[["urban", "n_kids", "n_kids14", "hhwt"]].copy())
    for s, r in hagg.iterrows():
        b = buf[s]
        b["w_hh"] += r.w_hh; b["kw"] += r.kw; b["pw"] += r.pw
        b["uw"] += r.uw; b["n_hh"] += r.n_hh
    for s, v in unl.items():
        buf[s]["unlinked_w"] += float(v)
    for s, v in nk_tot.items():
        buf[s]["nk_tot"] += float(v)
    for s, v in nk_link.items():
        buf[s]["nk_link"] += float(v)
    for s, r in c49.iterrows():
        buf[s]["ceb_s"] += r["sum"]; buf[s]["ceb_n"] += r["size"]
    for s, r in c45.iterrows():
        buf[s]["ceb45_s"] += r["sum"]; buf[s]["ceb45_n"] += r["size"]


def flush(sid, buf, rows, done):
    b = buf.pop(sid)
    iso, year = sample_key(sid)
    stem = f"mother_marg_{iso.lower()}_{year}"
    mom = (pd.concat(b["mom"], ignore_index=True) if b["mom"]
           else pd.DataFrame(columns=["urban", "n_kids", "n_kids14", "hhwt"]))
    if stem not in done:
        out = mom.rename(columns={"n_kids": "n_kids_mother",
                                  "n_kids14": "n_kids14_mother", "hhwt": "weight"})
        out.to_parquet(OUTDIR / f"{stem}.parquet", index=False)
    wm = mom.hhwt.sum()
    w_hh = b["w_hh"] or np.nan
    kpm = float((mom.hhwt * mom.n_kids).sum() / wm) if wm else np.nan
    k14pm = float((mom.hhwt * mom.n_kids14).sum() / wm) if wm else np.nan
    hh_size = b["pw"] / w_hh
    rows.append({
        "iso3": iso, "year": year, "n_hh": int(b["n_hh"]), "n_mothers": len(mom),
        "kids_per_mother": kpm, "kids14_per_mother": k14pm,
        "ceb_4049": (b["ceb_s"] / b["ceb_n"]) if b["ceb_n"] else np.nan,
        "ceb_4549": (b["ceb45_s"] / b["ceb45_n"]) if b["ceb45_n"] else np.nan,
        "n_women_4049": int(b["ceb_n"]),
        "kids_per_hh": b["kw"] / w_hh, "hh_size": hh_size,
        "urban_share": b["uw"] / w_hh,
        "exact_link_rate": (b["nk_link"] / b["nk_tot"]) if b["nk_tot"] else np.nan,
        "unlinked_kid_share": (b["unlinked_w"] / b["kw"]) if b["kw"] else np.nan,
        "hh_grouping_ok": int(hh_size >= 1.5),
    })
    pd.DataFrame(rows).sort_values(["iso3", "year"]).to_csv(PANEL, index=False)
    print(f"  {iso} {year}: mothers {len(mom):>8,} | kids/mom {kpm:4.2f} | "
          f"CEB40-49 {rows[-1]['ceb_4049']:4.2f} | link {rows[-1]['exact_link_rate']*100:4.1f}% | "
          f"kids/hh {rows[-1]['kids_per_hh']:4.2f}", flush=True)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in OUTDIR.glob("mother_marg_*.parquet")}
    if done:
        print(f"resume: {len(done)} census marginals already on disk")
    rows, buf = [], defaultdict(_blank)
    leftover = None
    n = 0
    for ch in DF.dta_chunks(SRC, COLS, chunk_records=CHUNK):
        n += len(ch)
        df = ch if leftover is None else pd.concat([leftover, ch], ignore_index=True)
        # hold the trailing (sample,serial) so its household is completed next round
        last = df.iloc[-1]
        tail = (df["sample"] == last["sample"]) & (df.serial == last.serial)
        leftover = df[tail].copy()
        work = df[~tail]
        if len(work):
            process(work, buf)
            lead_sample = int(leftover["sample"].iloc[0])
            for sid in sorted([s for s in buf if s < lead_sample]):
                flush(sid, buf, rows, done)
        if n % 20_000_000 < CHUNK:
            print(f"  ... {n/1e6:.0f}M person rows", flush=True)
    if leftover is not None and len(leftover):
        process(leftover, buf)
    for sid in sorted(buf):
        flush(sid, buf, rows, done)
    print(f"TOTAL person rows: {n:,}\npanel -> {PANEL}")


if __name__ == "__main__":
    main()
