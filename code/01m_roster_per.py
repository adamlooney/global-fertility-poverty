"""01m_roster_per.py — person-level roster + mother assignment for Peru.

Emits data/clean/roster_per_{year}.parquet (one row per person). The frozen
hh_per_*.parquet files and the HH results are NOT touched.

Waves (= runner.COUNTRIES['per']['waves']): 1985, 1994, 2004, 2010, 2016, 2023.

  ENAHO 2004/2010/2016/2023 — real person roster from module 02 (enaho01-*-200.dta),
    members only (p204==1) to match 01_ingest_per.py. line=codperso, age=p208a,
    sex=p207 (1=hombre,2=mujer), relate=p203 (1=jefe,2=esposo/a,3=hijo/a). welfare,
    weight, urban built exactly as in 01_ingest_per.py from sumaria so household
    aggregates reproduce hh_per_{year}.parquet.
      - EXACT: ENAHO has NO survey mother line-number -> exact_mother = -1 for all
        (EXACT chain is therefore not available; PROB is the workhorse, as for any
        roster lacking a mother id).
      - PROB : the SAME mother-id-blind heuristic as Egypt. For each child (age<=17):
        among co-resident women aged 15-64 with (woman_age - child_age) in [14,45],
        prefer the head's spouse / female head (p203 in {1,2}); else the woman whose
        gap is closest to 27; tie -> lowest line. No eligible woman -> -1 (held fixed).

  ENNIV 1985 & 1994 — no usable person roster for mother assignment (1985 has no
    roster file at all; 1994's roster lacks relation/sex). Built HH-only by expanding
    each household (from hh_per_{year}.parquet) into n_members person rows, n_kids of
    them flagged is_child, carrying the hh weight/urban/welfare. exact_mother = -1 and
    prob_mother = -1 for all (FLAGGED HH-only). This reproduces the household kid
    aggregates exactly while signalling "no mother linkage" to 02b_transport_mother.

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(<=17), is_child14(<=14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "per"
CLEAN = ROOT / "data" / "clean"

CODES = {2004: 280, 2010: 279, 2016: 546, 2023: 906}
KEYS = ["conglome", "vivienda", "hogar"]
HH_ONLY = [1985, 1994]
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27  # plausible mother-child age gap

OUT_COLS = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]


# ---- shared helpers (mirror 01_ingest_per.py) -----------------------------
def _find(year, code, module, pattern):
    folder = RAW / f"enaho{year}" / f"modulo{module}" / f"{code}-Modulo{module}"
    hits = sorted(folder.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"{folder}/{pattern}")
    plain = [h for h in hits if "12g" not in h.name.lower()]
    return (plain or hits)[0]


def _norm_keys(df):
    for k in KEYS:
        df[k] = df[k].astype(str).str.strip().str.lstrip("0").replace("", "0")
    return df


def _hhid(df):
    return (df.conglome.astype(str) + "_" + df.vivienda.astype(str) + "_"
            + df.hogar.astype(str))


def _assign_prob(r):
    """mother-id-blind heuristic (identical rule to 01m_roster_egy.py)."""
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin([1, 2]).astype(int)  # head/spouse first
    j = kids.merge(women, on="hhid", how="inner")
    gap = j.wage - j.cage
    j = j[(gap >= GAP_LO) & (gap <= GAP_HI)].copy()
    j["score"] = j.pref * 1000 - (j.wage - j.cage - GAP_IDEAL).abs()
    j = j.sort_values(["hhid", "clin", "score", "wlin"],
                      ascending=[True, True, False, True])
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[["hhid", "clin", "wlin"]]
    r = r.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                on=["hhid", "line"], how="left")
    r["prob_mother"] = np.where(r.is_child.eq(1),
                                r.prob_mother.fillna(-1), -1).astype(int)
    return r


# ---- ENAHO (real roster) --------------------------------------------------
def build_enaho(year, code):
    code = CODES[year]
    # --- household-level welfare / weight / urban (exactly as 01_ingest_per.py)
    sumaria = pd.read_stata(_find(year, code, "34", "sumaria-*.dta"),
                            convert_categoricals=False)
    sumaria.columns = [c.lower() for c in sumaria.columns]
    sumaria = _norm_keys(sumaria)
    wcol = "factor07" if "factor07" in sumaria.columns else "factor"
    hh = pd.DataFrame({
        "hhid": _hhid(sumaria),
        "weight": pd.to_numeric(sumaria[wcol], errors="coerce"),
        "hh_welfare": pd.to_numeric(sumaria.inghog1d, errors="coerce"),
        "urban": (pd.to_numeric(sumaria.estrato, errors="coerce") <= 5).astype(int),
    })

    # --- person roster (module 02), members only (p204==1)
    rost = pd.read_stata(_find(year, code, "02", "enaho01-*-200.dta"),
                         convert_categoricals=False,
                         columns=KEYS + ["codperso", "p203", "p204", "p207", "p208a"])
    rost.columns = [c.lower() for c in rost.columns]
    rost = _norm_keys(rost)
    rost = rost[pd.to_numeric(rost.p204, errors="coerce") == 1].copy()
    r = pd.DataFrame({
        "hhid": _hhid(rost),
        "line": pd.to_numeric(rost.codperso, errors="coerce").astype("Int64"),
        "age": pd.to_numeric(rost.p208a, errors="coerce"),
        "female": (pd.to_numeric(rost.p207, errors="coerce") == 2).astype(int),
        "relate": pd.to_numeric(rost.p203, errors="coerce"),
    })
    r = r.dropna(subset=["line", "age"])
    r["line"] = r.line.astype(int)
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)

    # keep only persons whose household is in the welfare/weight frame (matches the
    # 1:1 sumaria<->roster contract of 01_ingest_per.py)
    r = r.merge(hh, on="hhid", how="inner")

    r["exact_mother"] = -1  # ENAHO has no survey mother line-number
    r = _assign_prob(r)

    out = r[OUT_COLS].dropna(subset=["hhid", "line", "weight", "hh_welfare"])
    out = out[out.weight > 0].reset_index(drop=True)
    return out


# ---- ENNIV (HH-only; expand hh parquet so aggregates match) ---------------
def build_hh_only(year):
    h = pd.read_parquet(CLEAN / f"hh_per_{year}.parquet")
    h = h[["hhid", "weight", "n_kids", "n_members", "welfare", "urban"]].copy()
    h["n_kids"] = h.n_kids.clip(lower=0).astype(int)
    h["n_members"] = h.n_members.clip(lower=0).astype(int)
    nrep = h.n_members.to_numpy()
    idx = np.repeat(np.arange(len(h)), nrep)
    rep = h.iloc[idx].reset_index(drop=True)
    # within-hh position 0..n_members-1
    pos = np.concatenate([np.arange(n) for n in nrep]) if len(nrep) else np.array([], int)
    rep["line"] = pos + 1
    rep["is_child"] = (pos < np.repeat(h.n_kids.to_numpy(), nrep)).astype(int)
    out = pd.DataFrame({
        "hhid": rep.hhid.astype(str),
        "line": rep.line.astype(int),
        "age": np.where(rep.is_child == 1, 5, 35),   # placeholder; PROB skipped here
        "female": 0,                                  # placeholder; unused (no linkage)
        "relate": np.nan,
        "weight": pd.to_numeric(rep.weight, errors="coerce"),
        "urban": pd.to_numeric(rep.urban, errors="coerce").fillna(0).astype(int),
        "hh_welfare": pd.to_numeric(rep.welfare, errors="coerce"),
        "is_child": rep.is_child.astype(int),
        "is_child14": rep.is_child.astype(int),       # no 0-14 split in HH file
        "exact_mother": -1,
        "prob_mother": -1,
    })
    return out[OUT_COLS].reset_index(drop=True)


# ---- verification vs frozen hh_per_{year}.parquet -------------------------
def verify(year, out):
    h = pd.read_parquet(CLEAN / f"hh_per_{year}.parquet")
    # roster household aggregates
    rg = out.groupby("hhid").agg(weight=("weight", "first"),
                                 n_members=("line", "count"),
                                 n_kids=("is_child", "sum")).reset_index()
    pop_r = (rg.weight * rg.n_members).sum() / 1e6
    pop_h = (h.weight * h.n_members).sum() / 1e6
    kph_r = np.average(rg.n_kids, weights=rg.weight)
    kph_h = np.average(h.n_kids, weights=h.weight)
    dpop = abs(pop_r / pop_h - 1) * 100 if pop_h else np.nan
    dk = abs(kph_r / kph_h - 1) * 100 if kph_h else np.nan
    ok = (dpop < 1.0) and (dk < 1.0)
    flag = "" if ok else "  <<< MISMATCH >1%"
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    plk = (pr / nk * 100) if nk else 0.0
    print(f"PER {year}: roster pop {pop_r:6.1f}M vs hh {pop_h:6.1f}M (d {dpop:4.2f}%) | "
          f"kids/hh {kph_r:.3f} vs {kph_h:.3f} (d {dk:4.2f}%) | "
          f"PROB-linked {plk:4.1f}%{flag}")
    return ok


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or None
    waves = [1985, 1994, 2004, 2010, 2016, 2023]
    for year in waves:
        if only and year not in only:
            continue
        out = (build_hh_only(year) if year in HH_ONLY
               else build_enaho(year, CODES[year]))
        out.to_parquet(CLEAN / f"roster_per_{year}.parquet", index=False)
        verify(year, out)
    print("done -> data/clean/roster_per_*.parquet")


if __name__ == "__main__":
    main()
