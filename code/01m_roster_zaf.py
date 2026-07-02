"""01m_roster_zaf.py — person-level roster + mother assignment for South Africa.

Emits data/clean/roster_zaf_{year}.parquet (one row per resident person). The
frozen household files hh_zaf_*.parquet are NOT touched; this script only reads the
SAME raw files / welfare / weight / urban / kid-count conventions as
code/01_ingest_zaf.py, so the roster's HOUSEHOLD AGGREGATES reproduce hh_zaf_*.

Waves (runner COUNTRIES['zaf']['waves']): 1993, 2010, 2014, 2022.

Mother assignment, two ways (per 01m_roster_egy.py):
  - EXACT : child -> the survey's own mother line-number, kept only when it
            resolves to a co-resident person. Available in 1993 (PSLSD `mother`),
            2014 (LCS Q115MOTHNO, gated Q114MOTHINHH==1) and 2022 (IES
            HHC_MOTH_NAME — despite the name it stores a PERSON NUMBER, gated
            HHC_MOTH_PARTHH==1). 2010 IES has NO parent-link variable, so
            exact_mother = -1 for ALL of 2010 (the EXACT chain is therefore not
            feasible; 02b only runs HH + PROB).
  - PROB  : the SAME mother-id-blind heuristic as Egypt. For each child (age<=17):
            among co-resident women aged 15-64 with (woman_age - child_age) in
            [14,45], prefer the head's spouse / female head; else the woman whose
            age gap is closest to 27; tie -> lowest line. No eligible woman ->
            UNRESOLVED (-1, held fixed downstream).

Per-wave head/spouse relationship codes differ and are confirmed against the
embedded value labels / age-sex distributions:
  1993 PSLSD rel_head : 1=head, 3=spouse (98% female) -> pref={1,3}
  2010 IES Q15RELATIONSHIP / 2014 Q16RELATION / 2022 HHC_RELATIONSHIP :
                        1=head, 2=husband/wife/partner -> pref={1,2}

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zaf"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


# ----------------------------------------------------------------------------- helpers
def _assemble(r, pref_codes):
    """Given a frame with columns hhid, line, age, female, relate, weight, urban,
    hh_welfare and a possibly-set exact_mother, add is_child/is_child14 and the
    PROB heuristic, then return the canonical column order."""
    r = r.copy()
    r["age"] = pd.to_numeric(r.age, errors="coerce")
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    if "exact_mother" not in r.columns:
        r["exact_mother"] = -1
    r["exact_mother"] = r.exact_mother.astype("int64")

    # ---- PROB: mother-id-blind heuristic via children x co-resident women join
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin(pref_codes).astype(int)
    j = kids.merge(women, on="hhid", how="inner")
    gap = j.wage - j.cage
    j = j[(gap >= GAP_LO) & (gap <= GAP_HI)].copy()
    j["score"] = j.pref * 1000 - (j.wage - j.cage - GAP_IDEAL).abs()
    j = j.sort_values(["hhid", "clin", "score", "wlin"],
                      ascending=[True, True, False, True])
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[
        ["hhid", "clin", "wlin"]]
    r = r.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                on=["hhid", "line"], how="left")
    r["prob_mother"] = np.where(r.is_child.eq(1),
                                r.prob_mother.fillna(-1), -1).astype("int64")

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    return out


def _exact_from_motherno(r, moth_col, present_mask, sentinels):
    """Resolve exact_mother from a within-hh mother line-number column.
    Keeps a child's value only if (present_mask), the value is a real line
    (not a sentinel / <=0), and it resolves to a co-resident `line`."""
    pnset = r.groupby("hhid")["line"].apply(set)
    mc = pd.to_numeric(r[moth_col], errors="coerce")
    cand = (present_mask & mc.notna() & (mc > 0) & ~mc.isin(sentinels)
            & r.is_child.eq(1)).to_numpy()

    def _resolves(hhid, val):
        s = pnset.get(hhid)
        return bool(s) and (int(val) in s)

    resolves = np.array([_resolves(h, v) if c else False
                         for h, v, c in zip(r.hhid, mc, cand)])
    return np.where(resolves, mc.fillna(-1), -1).astype("int64")


# ----------------------------------------------------------------------------- 1993
def build_1993():
    base = RAW / "pslsd1993"
    r = pd.read_stata(base / "Stata" / "Group A" / "pslsd 1993 m8_hrost.dta",
                      convert_categoricals=False,
                      columns=["hhid", "pcode", "mcode", "rel_head",
                               "gender_c", "age", "mother"])
    r = r[r.mcode == 1].copy()          # members only — reproduces hhsizem exactly
    r["hhid"] = r.hhid.astype(int)
    r = r.rename(columns={"pcode": "line", "rel_head": "relate"})
    # gender_c is a STRING "F"/"M" (sentinel "-1")
    r["female"] = (r.gender_c.astype(str).str.upper() == "F").astype(int)
    r["age"] = pd.to_numeric(r.age, errors="coerce")
    r["is_child"] = (r.age <= 17).astype(int)   # need is_child before exact resolve

    # welfare = totmexp (hhexptl); weight = rcweight; urban = metro in {1,2}
    e = pd.read_stata(base / "Stata" / "Group D" / "pslsd 1993 hhexptl.dta",
                      convert_categoricals=False, columns=["hhid", "totmexp"])
    s = pd.read_stata(base / "Stata" / "Group C" / "pslsd 1993 strata2.dta",
                      convert_categoricals=False,
                      columns=["hhid", "rcweight", "metro"])
    hh = e.merge(s, on="hhid", how="inner", validate="1:1")
    hh = pd.DataFrame({
        "hhid": hh.hhid.astype(int),
        "hh_welfare": pd.to_numeric(hh.totmexp, errors="coerce"),
        "weight": pd.to_numeric(hh.rcweight, errors="coerce"),
        "urban": pd.to_numeric(hh.metro, errors="coerce").isin([1, 2]).astype(int)})
    r = r.merge(hh, on="hhid", how="inner")

    # EXACT: `mother` stores the mother's pcode; sentinels 88/99 and negatives
    r["exact_mother"] = _exact_from_motherno(
        r, "mother", present_mask=pd.Series(True, index=r.index),
        sentinels={88, 99})
    return _assemble(r, pref_codes=[1, 3])


# ----------------------------------------------------------------------------- 2010
def build_2010():
    h = pd.read_stata(RAW / "ies2010" / "Stata12" /
                      "IES 2010-2011 House_info_v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "Consumptions", "Full_calwgt",
                               "Settlement_type"])
    p = pd.read_stata(RAW / "ies2010" / "Stata12" /
                      "IES 2010-2011 Person_info_v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "PERSONNO", "Q12SEX", "Q14AGE",
                               "Q15RELATIONSHIP"])
    r = pd.DataFrame({
        "hhid": p.UQNO.astype(str),
        "line": pd.to_numeric(p.PERSONNO, errors="coerce"),
        "age": pd.to_numeric(p.Q14AGE, errors="coerce").where(lambda x: x <= 120),
        "female": (pd.to_numeric(p.Q12SEX, errors="coerce") == 2).astype(int),
        "relate": pd.to_numeric(p.Q15RELATIONSHIP, errors="coerce")})
    hh = pd.DataFrame({
        "hhid": h.UQNO.astype(str),
        "hh_welfare": pd.to_numeric(h.Consumptions, errors="coerce"),
        "weight": pd.to_numeric(h.Full_calwgt, errors="coerce"),
        "urban": pd.to_numeric(h.Settlement_type, errors="coerce")
        .isin([1, 2]).astype(int)})
    r = r.merge(hh, on="hhid", how="inner")
    r["exact_mother"] = -1                       # no parent-link variable in IES 2010
    return _assemble(r, pref_codes=[1, 2])


# ----------------------------------------------------------------------------- 2014
def build_2014():
    h = pd.read_stata(RAW / "lcs2014" / "stata" /
                      "lcs-2014-2015-households-v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "expenditure", "expenditure_inkind",
                               "hholds_wgt", "SETTLEMENT_TYPE"])
    p = pd.read_stata(RAW / "lcs2014" / "stata" /
                      "lcs-2014-2015-persons-final-v1.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "PERSONNO", "Q12SEX", "Q14AGE",
                               "Q16RELATION", "Q114MOTHINHH", "Q115MOTHNO"])
    r = pd.DataFrame({
        "hhid": p.UQNO.astype(str),
        "line": pd.to_numeric(p.PERSONNO, errors="coerce"),
        "age": pd.to_numeric(p.Q14AGE, errors="coerce").where(lambda x: x <= 120),
        "female": (pd.to_numeric(p.Q12SEX, errors="coerce") == 2).astype(int),
        "relate": pd.to_numeric(p.Q16RELATION, errors="coerce"),
        "_mothinhh": pd.to_numeric(p.Q114MOTHINHH, errors="coerce"),
        "_mothno": pd.to_numeric(p.Q115MOTHNO, errors="coerce")})
    hh = pd.DataFrame({
        "hhid": h.UQNO.astype(str),
        "hh_welfare": (pd.to_numeric(h.expenditure, errors="coerce").fillna(0)
                       + pd.to_numeric(h.expenditure_inkind, errors="coerce")
                       .fillna(0)),
        "weight": pd.to_numeric(h.hholds_wgt, errors="coerce"),
        "urban": pd.to_numeric(h.SETTLEMENT_TYPE, errors="coerce")
        .isin([1, 2]).astype(int)})
    r = r.merge(hh, on="hhid", how="inner")
    r["is_child"] = (r.age <= 17).astype(int)
    r["exact_mother"] = _exact_from_motherno(
        r, "_mothno", present_mask=(r._mothinhh == 1), sentinels={88, 99})
    r = r.drop(columns=["_mothinhh", "_mothno"])
    return _assemble(r, pref_codes=[1, 2])


# ----------------------------------------------------------------------------- 2022
def build_2022():
    h = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-households-v1.2.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "EXPENDITURE", "EXPENDITURE_INKIND",
                               "HHOLD_WGT"])
    geo = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-geography-v1.2.dta",
                        convert_categoricals=False,
                        columns=["UQNO", "SETTLEMENT_TYPE"])
    h = h.merge(geo, on="UQNO", how="left", validate="1:1")
    p = pd.read_stata(RAW / "ies2022" / "ies-2022-2023-person-v1.2.dta",
                      convert_categoricals=False,
                      columns=["UQNO", "PERSONNO", "SEX", "AGE",
                               "HHC_RELATIONSHIP", "HHC_MOTH_PARTHH",
                               "HHC_MOTH_NAME"])
    r = pd.DataFrame({
        "hhid": p.UQNO.astype(str),
        "line": pd.to_numeric(p.PERSONNO, errors="coerce"),
        "age": pd.to_numeric(p.AGE, errors="coerce").where(lambda x: x <= 120),
        "female": (pd.to_numeric(p.SEX, errors="coerce") == 2).astype(int),
        "relate": pd.to_numeric(p.HHC_RELATIONSHIP, errors="coerce"),
        "_mothinhh": pd.to_numeric(p.HHC_MOTH_PARTHH, errors="coerce"),
        "_mothno": pd.to_numeric(p.HHC_MOTH_NAME, errors="coerce")})
    hh = pd.DataFrame({
        "hhid": h.UQNO.astype(str),
        "hh_welfare": (pd.to_numeric(h.EXPENDITURE, errors="coerce").fillna(0)
                       + pd.to_numeric(h.EXPENDITURE_INKIND, errors="coerce")
                       .fillna(0)),
        "weight": pd.to_numeric(h.HHOLD_WGT, errors="coerce"),
        "urban": (pd.to_numeric(h.SETTLEMENT_TYPE, errors="coerce") == 1)
        .astype(int)})
    r = r.merge(hh, on="hhid", how="inner")
    r["is_child"] = (r.age <= 17).astype(int)
    # HHC_MOTH_NAME is mislabelled — it stores a PERSON NUMBER (int8, 1..30, 88=NA)
    r["exact_mother"] = _exact_from_motherno(
        r, "_mothno", present_mask=(r._mothinhh == 1), sentinels={88, 99})
    r = r.drop(columns=["_mothinhh", "_mothno"])
    return _assemble(r, pref_codes=[1, 2])


BUILD = {1993: build_1993, 2010: build_2010, 2014: build_2014, 2022: build_2022}


# ----------------------------------------------------------------------------- verify
def verify(out, year):
    """Weighted children-per-hh and weighted population from the roster vs the
    frozen hh_zaf_{year}.parquet. is_child uses age<=17 to mirror the hh ingest."""
    hhp = pd.read_parquet(CLEAN / f"hh_zaf_{year}.parquet")
    g = out.groupby("hhid").agg(weight=("weight", "first"),
                                n_members=("line", "size"),
                                n_kids=("is_child", "sum"))
    pop_r = float((g.weight * g.n_members).sum())
    kph_r = float(np.average(g.n_kids, weights=g.weight))
    pop_h = float((hhp.weight * hhp.n_members).sum())
    kph_h = float(np.average(hhp.n_kids, weights=hhp.weight))
    exok = "n/a"
    nk = int(out.is_child.sum())
    if nk:
        ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
        pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
        exok = f"EXACT {ex/nk*100:4.1f}% | PROB {pr/nk*100:4.1f}%"
    dp = (pop_r / pop_h - 1) * 100
    dk = (kph_r / kph_h - 1) * 100
    flag = "" if (abs(dp) < 1 and abs(dk) < 1) else "  <-- CHECK >1%"
    print(f"{year}: hh={len(g):>6,} | pop roster {pop_r/1e6:6.2f}M vs hh "
          f"{pop_h/1e6:6.2f}M ({dp:+.2f}%) | kids/hh roster {kph_r:.3f} vs hh "
          f"{kph_h:.3f} ({dk:+.2f}%) | {exok}{flag}")
    return abs(dp) < 1 and abs(dk) < 1


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(BUILD)
    for year in only:
        out = BUILD[year]()
        out.to_parquet(CLEAN / f"roster_zaf_{year}.parquet")
        verify(out, year)
    print("done -> data/clean/roster_zaf_*.parquet")


if __name__ == "__main__":
    main()
