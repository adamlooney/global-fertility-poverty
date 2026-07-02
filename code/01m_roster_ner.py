"""01m_roster_ner.py — person-level roster + mother assignment for Niger (WAEMU EHCVM).

Emits data/clean/roster_ner_{year}.parquet (one row per resident person). hh_*.parquet
is NOT touched (the frozen household files and HH results stay valid).

Niger's EHCVM individu file (ehcvm_individu_ner{yyyy}.dta) has NO survey mother
line-number (it carries sexe / age / lien-de-parente / resid, but nothing like
Egypt's `pmothid`). So:
  - EXACT : not available -> exact_mother = -1 for everyone.
  - PROB  : the SAME mother-id-blind heuristic used for Egypt. For each child
            (age<=17): among co-resident women aged 15-64 with
            (woman_age - child_age) in [14,45], pick the head's spouse / female
            head first (lien in {1,2}), else the woman whose age gap is closest
            to 27; tie -> lowest line. No eligible woman -> UNRESOLVED (-1, held
            fixed downstream, not silently assigned).

Household construction is copied EXACTLY from code/01_ingest_ehcvm.py so the
per-household aggregates this roster implies (resident members, kids age<=17,
weight, welfare = pcexp*hhsize, urban = milieu==1) reproduce hh_ner_{year}.parquet.

Variable meanings verified against the .dta value labels:
  sexe : 1=Masculin, 2=Feminin            -> female = (sexe==2)
  lien : 1=Chef de menage, 2=Conjoint(e), -> head/spouse = lien in {1,2}
         3=Fils/Fille, ...
  resid: 1=resident                        -> roster = resident members only
  milieu: 1=urban, 2=rural                 -> urban = (milieu==1)

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(0-17), is_child14(0-14), exact_mother (always -1 here), prob_mother.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ner"
OUT = ROOT / "data" / "clean"
WAVES = [2018, 2021]
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap
FEMALE_CODE = 2                           # EHCVM: 1=Masculin, 2=Feminin
HEADSPOUSE = {1, 2}                        # lien: 1=Chef, 2=Conjoint(e)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _find(year, stem):
    d = RAW / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_{stem}_*ner{year}.dta")) or \
        sorted(d.glob(f"ehcvm_{stem}_ner{year}.dta"))
    if not hits:
        raise FileNotFoundError(f"ner {year}: no ehcvm_{stem} file in {d}")
    return hits[0]


def build(year):
    # ---- welfare (household) file: weight, welfare aggregate, urban -------------
    w = pd.read_stata(_find(year, "welfare"), convert_categoricals=False)
    base = pd.DataFrame({
        "weight": _num(w.hhweight).to_numpy(),
        "hh_welfare": (_num(w.pcexp) * _num(w.hhsize)).to_numpy(),
        "urban": (_num(w.milieu) == 1).astype(int).to_numpy(),
        "hhsize": _num(w.hhsize).to_numpy()},
        index=w.hhid.astype(str).str.strip())

    # ---- individu (person) roster: resident members only -----------------------
    ind = pd.read_stata(_find(year, "individu"), convert_categoricals=False,
                        columns=["hhid", "numind", "resid", "sexe", "age", "lien"])
    ind = ind[_num(ind.resid).fillna(1) == 1].copy()
    ind["hhid"] = ind.hhid.astype(str).str.strip()
    ind["line"] = _num(ind.numind)
    ind["age"] = _num(ind.age).where(lambda a: a <= 120, np.nan)
    ind["female"] = (_num(ind.sexe) == FEMALE_CODE).astype(int)
    ind["relate"] = _num(ind.lien)
    ind["is_child"] = (ind.age <= 17).astype(int)
    ind["is_child14"] = (ind.age <= 14).astype(int)

    # join household-level fields; inner join (== ingest's kids.join(base, "inner"))
    r = ind.join(base, on="hhid", how="inner")
    r["exact_mother"] = -1   # no survey mother-id in EHCVM

    # ---- PROB: mother-id-blind heuristic via children x co-resident women -------
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin(HEADSPOUSE).astype(int)   # head/spouse first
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

    # ---- match the frozen HH ingest filters so aggregates line up ---------------
    # ingest keeps hh with weight>0, n_members>0, welfare>=0 (and drops NaN rows).
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]).copy()
    out = out[(out.weight > 0) & (out.hh_welfare >= 0)]
    # drop any household the frozen aggregate dropped (e.g. n_members==0 can't occur
    # here because a roster row exists, but keep the guard explicit & symmetric)
    out["exact_mother"] = out.exact_mother.astype(int)
    out["line"] = out.line.astype(int)
    out = out.reset_index(drop=True)
    out.to_parquet(OUT / f"roster_ner_{year}.parquet")

    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT-linked   0.0% (no mother-id) | "
          f"PROB-linked {pr/nk*100:4.1f}% | female={out.female.mean():.2f}")
    return out


def verify(year):
    """Weighted children-per-hh and weighted population from the roster vs the
    frozen hh_ner_{year}.parquet (target ~1%)."""
    roster = pd.read_parquet(OUT / f"roster_ner_{year}.parquet")
    hh = pd.read_parquet(OUT / f"hh_ner_{year}.parquet")
    # collapse roster to household level
    g = roster.groupby("hhid").agg(weight=("weight", "first"),
                                   n_members=("line", "size"),
                                   n_kids=("is_child", "sum"))
    r_pop = float((g.weight * g.n_members).sum())
    r_kph = float(np.average(g.n_kids, weights=g.weight))
    h_pop = float((hh.weight * hh.n_members).sum())
    h_kph = float(np.average(hh.n_kids, weights=hh.weight))
    dpop = (r_pop - h_pop) / h_pop * 100
    dkph = (r_kph - h_kph) / h_kph * 100
    flag = "" if (abs(dpop) <= 1 and abs(dkph) <= 1) else "  <-- MISMATCH >1%"
    print(f"  VERIFY {year}: pop roster {r_pop/1e6:7.3f}M vs hh {h_pop/1e6:7.3f}M "
          f"({dpop:+.2f}%) | kids/hh roster {r_kph:.3f} vs hh {h_kph:.3f} "
          f"({dkph:+.2f}%) | hh-count roster {len(g):,} vs hh {len(hh):,}{flag}")
    return abs(dpop) <= 1 and abs(dkph) <= 1


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = [int(x) for x in sys.argv[1:]] or WAVES
    for y in only:
        build(y)
        verify(y)
    print("done -> data/clean/roster_ner_*.parquet")
