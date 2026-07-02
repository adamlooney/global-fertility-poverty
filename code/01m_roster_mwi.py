"""01m_roster_mwi.py — person-level roster + mother assignment for Malawi (IHS2 2004, IHS5 2019).

Emits data/clean/roster_mwi_{year}.parquet (one row per person). hh_*.parquet is NOT
touched (the frozen household files + HH results stay valid). Household aggregates
(weighted population, children-per-hh, urban share) are built to MATCH
data/clean/hh_mwi_{year}.parquet — welfare/weight/urban are merged from the same HH
source files that 01_ingest_mwi.py uses, so they are identical by construction.

Source variables (confirmed against labels + value distributions):
  2004 ihs2_individ.dta : case_id (hhid), memid (line/ID CODE), age, b03 SEX(2=Female),
                          b04 RELATIONSHIP TO HEAD (1=Head,2=Wife/Husband,3=Child...).
                          NO mother id -> exact_mother = -1 for all.
        HH: ihs2_pov.dta  rexpagg (welfare), hhwght (weight), reside (urban, code 0=Urban).
  2019 HH_MOD_B.dta     : case_id (hhid), PID (line/ID Code), hh_b05a age (Visit1),
                          hh_b03 Sex(2=FEMALE), hh_b04 Relationship to Head (same codes).
                          EXACT mother = hh_b19b (mother's PID) when hh_b19a==1 (MEMBER OF HH).
        HH: ihs5_consumption_aggregate.dta rexpagg (welfare), hh_wgt (weight),
                          urban (code 1=Urban).

Mother assignment, two ways:
  - EXACT : child -> survey mother line-number, kept only when it resolves to a
            co-resident person (its PID exists in the same hh). 2004 has none.
  - PROB  : a deterministic heuristic that is BLIND to the survey mother id (the SAME
            rule as Egypt). For each child (age<=17): among co-resident women aged 15-64
            with (woman_age - child_age) in [14,45], prefer head's spouse / female head,
            else the woman whose age gap is closest to 27; tie -> lowest line. No eligible
            woman -> UNRESOLVED (-1, held fixed, not silently assigned).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child (age<=17), is_child14 (age<=14), exact_mother (line# or -1),
prob_mother (line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mwi"
OUT = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _load_2004():
    """Returns (roster_df, hh_df) with standardized columns; mother absent -> NaN."""
    r = pd.read_stata(RAW / "ihs2004" / "ihs2_individ.dta",
                      convert_categoricals=False,
                      columns=["case_id", "memid", "age", "b03", "b04"])
    r = r.rename(columns={"case_id": "hhid", "memid": "line", "b03": "sex",
                          "b04": "relate"})
    r["mother_line"] = np.nan          # no mother id in 2004
    # HH source — identical to 01_ingest_mwi.ingest_2004 (urban: reside, code 0=Urban)
    hh = pd.read_stata(RAW / "ihs2004" / "ihs2_pov.dta",
                       convert_categoricals=False,
                       columns=["case_id", "reside", "hhwght", "rexpagg"])
    hh = hh.rename(columns={"case_id": "hhid", "hhwght": "weight",
                            "rexpagg": "hh_welfare"})
    hh["urban"] = pd.to_numeric(hh.reside, errors="coerce").isin([0]).astype(int)
    return r, hh[["hhid", "weight", "urban", "hh_welfare"]]


def _load_2019():
    r = pd.read_stata(RAW / "ihs2019" / "HH_MOD_B.dta", convert_categoricals=False,
                      columns=["case_id", "PID", "hh_b05a", "hh_b03", "hh_b04",
                               "hh_b19a", "hh_b19b"])
    r = r.rename(columns={"case_id": "hhid", "PID": "line", "hh_b05a": "age",
                          "hh_b03": "sex", "hh_b04": "relate"})
    # EXACT mother = hh_b19b only when hh_b19a == 1 (MEMBER OF HH); else missing
    r["mother_line"] = np.where(pd.to_numeric(r.hh_b19a, errors="coerce") == 1,
                                pd.to_numeric(r.hh_b19b, errors="coerce"), np.nan)
    r = r.drop(columns=["hh_b19a", "hh_b19b"])
    # HH source — identical to 01_ingest_mwi.ingest_2019 (urban: urban, code 1=Urban)
    hh = pd.read_stata(RAW / "ihs2019" / "ihs5_consumption_aggregate.dta",
                       convert_categoricals=False,
                       columns=["case_id", "urban", "hh_wgt", "rexpagg"])
    hh = hh.rename(columns={"case_id": "hhid", "hh_wgt": "weight",
                            "rexpagg": "hh_welfare"})
    hh["urban"] = pd.to_numeric(hh.urban, errors="coerce").isin([1]).astype(int)
    return r, hh[["hhid", "weight", "urban", "hh_welfare"]]


LOADERS = {2004: _load_2004, 2019: _load_2019}


def build(year):
    r, hh = LOADERS[year]()
    r["hhid"] = r.hhid.astype(str).str.strip()
    hh["hhid"] = hh.hhid.astype(str).str.strip()
    r["line"] = pd.to_numeric(r.line, errors="coerce")
    r["age"] = pd.to_numeric(r.age, errors="coerce").where(lambda x: x <= 120)
    r["female"] = (pd.to_numeric(r.sex, errors="coerce") == 2).astype(int)
    r["relate"] = pd.to_numeric(r.relate, errors="coerce")
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)

    # household-level welfare/weight/urban from the SAME files 01_ingest uses
    r = r.merge(hh, on="hhid", how="left")

    # ---- EXACT: survey mother line, kept only if it resolves to a co-resident person
    pnset = r.groupby("hhid")["line"].apply(lambda s: set(s.dropna().astype(int)))

    def _resolves(row):
        s = pnset.get(row.hhid)
        ml = row.mother_line
        return bool(s) and pd.notna(ml) and (int(ml) in s)

    if r.mother_line.notna().any():
        valid = (r.is_child.eq(1) & r.mother_line.notna() & (r.mother_line > 0)
                 & r.apply(_resolves, axis=1))
        r["exact_mother"] = np.where(valid, r.mother_line.fillna(-1), -1).astype(int)
    else:
        r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical rule to Egypt)
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin([1, 2]).astype(int)   # head / spouse first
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
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out.to_parquet(OUT / f"roster_mwi_{year}.parquet")

    _verify(out, year)
    return out


def _verify(out, year):
    hh = pd.read_parquet(OUT / f"hh_mwi_{year}.parquet")
    # roster household aggregates
    g = out.groupby("hhid").agg(weight=("weight", "first"),
                                urban=("urban", "first"),
                                n_members=("line", "size"),
                                n_kids=("is_child", "sum"))
    # mirror the ingest cap: n_kids <= n_members (already true here, roster IS the source)
    pop_r = (g.weight * g.n_members).sum() / 1e6
    pop_h = (hh.weight * hh.n_members).sum() / 1e6
    kph_r = np.average(g.n_kids, weights=g.weight)
    kph_h = np.average(hh.n_kids, weights=hh.weight)
    urb_r = np.average(g.urban, weights=g.weight)
    urb_h = np.average(hh.urban, weights=hh.weight)
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(pop_r - pop_h) / pop_h * 100
    dkph = abs(kph_r - kph_h) / kph_h * 100
    durb = abs(urb_r - urb_h) / max(urb_h, 1e-9) * 100
    print(f"=== MWI {year} roster ===")
    print(f"  persons {len(out):>7,} | children {nk:>6,} | female {out.female.mean():.3f}")
    print(f"  pop      roster {pop_r:7.3f}M  hh {pop_h:7.3f}M  | diff {dpop:5.2f}%")
    print(f"  kids/hh  roster {kph_r:7.3f}   hh {kph_h:7.3f}   | diff {dkph:5.2f}%")
    print(f"  urban    roster {urb_r:7.3f}   hh {urb_h:7.3f}   | diff {durb:5.2f}%")
    print(f"  EXACT-linked {ex/nk*100:4.1f}%  ({ex:,})  | PROB-linked {pr/nk*100:4.1f}%  ({pr:,})")
    flags = []
    if dpop > 1.0:
        flags.append(f"POP diff {dpop:.2f}% > 1%")
    if dkph > 1.0:
        flags.append(f"KIDS/HH diff {dkph:.2f}% > 1%")
    if ex == 0:
        flags.append("no survey mother id (EXACT all -1)")
    print("  FLAGS: " + ("; ".join(flags) if flags else "none (aggregates match)"))


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:]] or [2004, 2019]
    for y in years:
        build(y)
    print("done -> data/clean/roster_mwi_*.parquet")
