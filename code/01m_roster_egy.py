"""01m_roster_egy.py — person-level roster + mother assignment for Egypt (ERF HIECS).

Emits data/clean/roster_egy_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the base-7 household files and the frozen HH results stay valid).

Mother assignment, two ways:
  - EXACT   : child -> ERF `pmothid` (the survey's own mother line-number), kept only
              when the mother is flagged present (pmpres==1) and pmothid resolves to a
              co-resident person. ~97.7% of Egyptian children link.
  - PROB    : a deterministic heuristic that is BLIND to pmothid (it simulates a survey
              that lacks a mother id), so EXACT vs PROB is an honest validation of the
              heuristic. Rule for each child (age<=17): among co-resident women aged
              15-64 with (woman_age - child_age) in [14,45], pick the head's
              spouse / female head first, else the woman whose age gap is closest to 27;
              tie -> lowest line. No eligible woman -> UNRESOLVED (held fixed, not
              silently assigned).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare, is_child(0-17),
is_child14(0-14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"C:/Users/adaml/Downloads")
OUT = ROOT / "data" / "clean"
WAVES = {1999: "99", 2004: "04", 2008: "08", 2010: "10", 2012: "12",
         2015: "15", 2017: "17", 2019: "19", 2021: "21"}
VER = {y: ("V3" if y >= 2015 else "V2") for y in WAVES}
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _female_code(indpath):
    with pd.io.stata.StataReader(str(indpath)) as r:
        vl = r.value_labels().get("psex", {})
    for code, lab in vl.items():
        if "female" in str(lab).lower():
            return int(code)
    return 2  # ERF convention fallback


def build(year):
    yy, ver = WAVES[year], VER[year]
    indp = SRC / f"Egypt{yy}-IND-{ver}.dta"
    ind = pd.read_stata(indp, convert_categoricals=False,
                        columns=["caseser", "pnum", "page", "psex", "prel",
                                 "pmothid", "pmpres"])
    hh = pd.read_stata(SRC / f"Egypt{yy}-HH-{ver}.dta", convert_categoricals=False,
                       columns=["caseser", "hweight", "rururb", "totexp"])
    fcode = _female_code(indp)
    r = ind.rename(columns={"caseser": "hhid", "pnum": "line", "page": "age",
                            "prel": "relate"})
    r["female"] = (r.psex == fcode).astype(int)
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    r = r.merge(hh.rename(columns={"caseser": "hhid", "hweight": "weight",
                                   "totexp": "hh_welfare"}), on="hhid", how="left")
    r["urban"] = (r.rururb == 1).astype(int)

    # ---- EXACT: pmothid, kept only if mother present + resolves to a co-resident
    pnset = r.groupby("hhid")["line"].apply(set)
    def _resolves(row):
        s = pnset.get(row.hhid)
        return bool(s) and (row.pmothid in s)
    valid_exact = (r.pmpres == 1) & r.pmothid.notna() & (r.pmothid > 0) \
        & r.apply(_resolves, axis=1)
    r["exact_mother"] = np.where(r.is_child.eq(1) & valid_exact,
                                 r.pmothid, -1).astype(int)

    # ---- PROB: mother-id-blind heuristic via children x co-resident women join
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin([1, 2]).astype(int)   # head/spouse first
    j = kids.merge(women, on="hhid", how="inner")
    gap = j.wage - j.cage
    j = j[(gap >= GAP_LO) & (gap <= GAP_HI)].copy()
    j["score"] = j.pref * 1000 - (j.wage - j.cage - GAP_IDEAL).abs()
    j = j.sort_values(["hhid", "clin", "score", "wlin"],
                      ascending=[True, True, False, True])
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[["hhid", "clin", "wlin"]]
    r = r.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                on=["hhid", "line"], how="left")
    r["prob_mother"] = np.where(r.is_child.eq(1), r.prob_mother.fillna(-1), -1).astype(int)

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out.to_parquet(OUT / f"roster_egy_{year}.parquet")

    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT-linked {ex/nk*100:4.1f}% | PROB-linked {pr/nk*100:4.1f}% | "
          f"female={out.female.mean():.2f}")


if __name__ == "__main__":
    for y in WAVES:
        build(y)
    print("done -> data/clean/roster_egy_*.parquet")
