"""01m_roster_tza.py — person-level roster + mother assignment for Tanzania (HBS).

Emits data/clean/roster_tza_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household files / HH results stay valid). Household
aggregates rebuilt here (is_child sum, weighted pop) reproduce hh_tza_{year}.parquet
exactly — the welfare / weight / urban / kid-count logic is copied from
01_ingest_tza.py so HH / EXACT / PROB are apples-to-apples.

Waves (runner.COUNTRIES['tza']['waves'] = [2011, 2017]):
  2011 — HBS 2011-12 consaggr.sav, MEMBER-level. line=memid, age=Q04, sex=Q02
         (1=M,2=F), relate=Q05 (1=head, 2=spouse), LOC (urban = LOC!=2; 2=Rural),
         weight, welfare = AECONS*aeq (per-hh, broadcast). NO survey mother-id ->
         exact_mother = -1 for every person; PROB via the blind heuristic.
  2017 — HBS 2017-18 individual file. line=TUS__id, age=calc_age, sex=S1_2
         (1=M,2=F), relate=S1_1 (1=head, 2=spouse). EXACT mother = S2_6A (the
         roster line-number of the child's mother), kept when S2_6==95 ("mother
         living inside household") and the pointer resolves to a co-resident
         person. welfare/weight/urban joined from the Consumption Aggregate file
         (aecd*aeq; clustertype==2 -> urban) by HHID, exactly as 01_ingest_tza.py.

Mother assignment, two ways (identical contract to 01m_roster_egy.py):
  EXACT — child -> survey mother line-number, resolving to a co-resident person
          (2017 only; 2011 = -1 everywhere).
  PROB  — mother-id-BLIND heuristic: among co-resident women aged 15-64 with
          (woman_age - child_age) in [14,45], pick the head's spouse / female head
          first, else the woman whose gap is closest to 27; tie -> lowest line.
          No eligible woman -> -1 (held fixed, not silently assigned).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child (age<=17), is_child14 (age<=14), exact_mother (line# or -1),
prob_mother (line# or -1).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "tza"
OUT = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _assign(r):
    """Add exact_mother (already on r as a child-only line# or -1) is done by caller;
    here we add PROB via the mother-id-blind heuristic, then emit the schema."""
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
    return r


def _emit(r, year):
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    r = _assign(r)
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out.to_parquet(OUT / f"roster_tza_{year}.parquet")
    _verify(out, year)
    return out


def _verify(out, year):
    h = pd.read_parquet(OUT / f"hh_tza_{year}.parquet")
    # rebuild hh aggregates from roster the way the engine will (is_child sum)
    g = out.groupby("hhid").agg(n_kids=("is_child", "sum"),
                                n_members=("line", "size"),
                                weight=("weight", "first")).reset_index()
    pop_roster = float((g.weight * g.n_members).sum())
    pop_hh = float((h.weight * h.n_members).sum())
    kph_roster = float(np.average(g.n_kids, weights=g.weight))
    kph_hh = float(np.average(h.n_kids, weights=h.weight))
    dpop = abs(pop_roster - pop_hh) / pop_hh * 100
    dkph = abs(kph_roster - kph_hh) / kph_hh * 100
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag = "" if (dpop < 1 and dkph < 1) else "  <<< MISMATCH >1%"
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT {ex/nk*100:4.1f}% | PROB {pr/nk*100:4.1f}% | female {out.female.mean():.2f}")
    print(f"   verify  pop roster {pop_roster/1e6:7.3f}M vs hh {pop_hh/1e6:7.3f}M "
          f"(d={dpop:.2f}%) | kids/hh roster {kph_roster:.3f} vs hh {kph_hh:.3f} "
          f"(d={dkph:.2f}%){flag}")


def build_2011():
    d, _ = pyreadstat.read_sav(str(RAW / "hbs2011" / "consaggr.sav"),
                               usecols=["hhid", "memid", "Q02", "Q04", "Q05",
                                        "LOC", "weight", "AECONS", "aeq"])
    # age: cap >120 -> NaN (exactly as ingest); these persons drop out of roster
    age = _num(d.Q04).where(lambda x: x <= 120, np.nan)
    r = pd.DataFrame({
        "hhid": d.hhid.astype(str),
        "line": _num(d.memid),
        "age": age,
        "female": (_num(d.Q02) == 2).astype(int),
        "relate": _num(d.Q05),
        "weight": _num(d.weight),
        # LOC: 1=Urban, 2=Rural, 3=Dar -> urban = LOC != 2 (matches ingest)
        "urban": (_num(d.LOC) != 2).astype(int),
        "hh_welfare": _num(d.AECONS) * _num(d.aeq),   # per-hh, broadcast on members
    })
    r = r[r.age.notna()].copy()      # mirror ingest age-cap drop before kid sum
    r["exact_mother"] = -1           # no survey mother-id in 2011
    return _emit(r, 2011)


def build_2017():
    ind_f = glob.glob(str(RAW / "hbs2017" / "*" /
                          "HBS*Final_Individual_Data.dta"))[0]
    ind = pd.read_stata(ind_f, convert_categoricals=False,
                        columns=["HHID", "TUS__id", "S1_1", "S1_2", "calc_age",
                                 "S2_6", "S2_6A"])
    age = _num(ind.calc_age).where(lambda x: x <= 120, np.nan)
    r = pd.DataFrame({
        "hhid": ind.HHID.astype(str),
        "line": _num(ind.TUS__id),
        "age": age,
        "female": (_num(ind.S1_2) == 2).astype(int),
        "relate": _num(ind.S1_1),
        "_s26": _num(ind.S2_6),                       # 95 = mother inside hh
        "_mom": _num(ind.S2_6A.astype(str).str.strip().replace({"": np.nan})),
    })
    # welfare / weight / urban from the Consumption Aggregate file (== ingest)
    agg_f = glob.glob(str(RAW / "hbs2017" / "*" /
                          "HBS*Consumption Aggregate*.dta"))[0]
    p = pd.read_stata(agg_f, convert_categoricals=False,
                      columns=["HHID", "weight", "aecd", "aeq", "clustertype"])
    p = p.drop_duplicates("HHID")
    base = pd.DataFrame({
        "hhid": p.HHID.astype(str),
        "weight": _num(p.weight),
        "hh_welfare": _num(p.aecd) * _num(p.aeq),
        "urban": (_num(p.clustertype) == 2).astype(int),
    })
    r = r.merge(base, on="hhid", how="inner")    # inner == ingest's kids.join(base,'inner')
    r = r[r.age.notna()].copy()
    r["is_child"] = (r.age <= 17).astype(int)

    # ---- EXACT: S2_6A pointer, kept if mother flagged inside hh AND resolves
    moms = r[["hhid", "line", "female"]].rename(
        columns={"line": "_mom", "female": "_mfem"})
    chk = r.merge(moms, on=["hhid", "_mom"], how="left")
    chk = chk.drop_duplicates(["hhid", "line"])   # one row per person after self-join
    valid = chk.is_child.eq(1) & (chk._s26 == 95) & chk._mom.gt(0) & chk._mfem.notna()
    chk["exact_mother"] = np.where(valid, chk._mom, -1).astype(int)
    r = chk.drop(columns=["_s26", "_mom", "_mfem"])
    return _emit(r, 2017)


BUILD = {2011: build_2011, 2017: build_2017}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for y in (2011, 2017):
        BUILD[y]()
    print("done -> data/clean/roster_tza_*.parquet")
