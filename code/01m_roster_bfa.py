"""01m_roster_bfa.py — person-level roster + mother assignment for Burkina Faso (EHCVM).

Emits data/clean/roster_bfa_{year}.parquet (one row per resident person). The frozen
hh_bfa_{year}.parquet and the household-level results are NOT touched.

Source mirrors code/01_ingest_bfa.py / code/01_ingest_ehcvm.py exactly so that the
roster's household aggregates reproduce hh_bfa_{year}.parquet:
  - roster   : ehcvm_individu_bfa{yy}.dta, residents only (resid==1). age=age,
               female = (sexe==2), relate = lien (WAEMU: 1 head, 2 spouse,
               3 child-of-head; unlabeled ints), line = numind (2018) / pid (2021).
  - welfare  : ehcvm_welfare_*bfa{yy}.dta. hh_welfare = pcexp * hhsize (official
               aggregate), weight = hhweight, urban = (milieu==1). Joined onto each
               person by hhid (welfare and individu hhid schemes are identical).

Mother assignment, two ways:
  - EXACT : EHCVM carries NO mother line-number variable -> exact_mother = -1 for all.
  - PROB  : the SAME mother-id-blind heuristic used for Egypt. For each child
            (age<=17): among co-resident women aged 15-64 with (woman_age -
            child_age) in [14,45], pick the head's spouse / female head first
            (relate in {1,2}), else the woman whose age gap is closest to 27; tie ->
            lowest line. No eligible woman -> UNRESOLVED (-1, held fixed).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(<=17), is_child14(<=14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
ISO = "bfa"
WAVES = [2018, 2021]
LINE_VAR = {2018: "numind", 2021: "pid"}     # per-person index within household
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27       # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _welfare_file(year):
    d = RAW / ISO / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_welfare_*{ISO}{year}.dta")) or \
        sorted(d.glob(f"ehcvm_welfare_{ISO}{year}.dta"))
    if not hits:
        raise FileNotFoundError(f"{ISO} {year}: no ehcvm_welfare file in {d}")
    return hits[0]


def build(year):
    linevar = LINE_VAR[year]
    indp = RAW / ISO / f"ehcvm{year}" / f"ehcvm_individu_{ISO}{year}.dta"
    ind = pd.read_stata(indp, convert_categoricals=False,
                        columns=["hhid", linevar, "resid", "sexe", "age", "lien"])
    # residents only (matches 01_ingest_ehcvm resid==1 roster used for kid counts)
    ind = ind[_num(ind.resid).fillna(1) == 1].copy()

    r = pd.DataFrame({
        "hhid": ind.hhid.astype(str).str.strip(),
        "line": _num(ind[linevar]).astype("Int64"),
        "age": _num(ind.age).where(lambda a: a <= 120, np.nan),
        "female": (_num(ind.sexe) == 2).astype(int),
        "relate": _num(ind.lien).astype("Int64"),
    })
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)

    # ---- household welfare / weight / urban (exactly as in 01_ingest_ehcvm)
    w = pd.read_stata(_welfare_file(year), convert_categoricals=False)
    hh = pd.DataFrame({
        "hhid": w.hhid.astype(str).str.strip(),
        "hh_welfare": (_num(w.pcexp) * _num(w.hhsize)).to_numpy(),
        "weight": _num(w.hhweight).to_numpy(),
        "urban": (_num(w.milieu) == 1).astype(int).to_numpy(),
    })
    r = r.merge(hh, on="hhid", how="left")

    # ---- EXACT: EHCVM has no mother line-number -> -1 for everyone
    r["exact_mother"] = -1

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
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[
        ["hhid", "clin", "wlin"]]
    r = r.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                on=["hhid", "line"], how="left")
    r["prob_mother"] = np.where(r.is_child.eq(1),
                                r.prob_mother.fillna(-1), -1).astype(int)

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "age", "weight", "hh_welfare"]).reset_index(drop=True)
    out["line"] = out.line.astype(int)
    out["relate"] = out.relate.astype("Int64")
    out.to_parquet(CLEAN / f"roster_{ISO}_{year}.parquet")

    _verify(year, out)
    return out


def _verify(year, out):
    """Roster household aggregates must match hh_bfa_{year}.parquet within ~1%."""
    hp = pd.read_parquet(CLEAN / f"hh_{ISO}_{year}.parquet")
    # roster -> per-hh kids and members
    ag = out.groupby("hhid").agg(n_kids=("is_child", "sum"),
                                 n_members=("line", "size"),
                                 weight=("weight", "first")).reset_index()
    r_pop = (ag.weight * ag.n_members).sum()
    r_kph = np.average(ag.n_kids, weights=ag.weight)
    h_pop = (hp.weight * hp.n_members).sum()
    h_kph = np.average(hp.n_kids, weights=hp.weight)
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(r_pop - h_pop) / h_pop * 100
    dkph = abs(r_kph - h_kph) / h_kph * 100
    ok = (dpop <= 1.0) and (dkph <= 1.0)
    print(f"{year}: {len(out):>7,} persons | hh {ag.hhid.nunique():>5,} | "
          f"children {nk:>6,} | PROB-linked {pr/nk*100:4.1f}% | "
          f"female={out.female.mean():.3f} | EXACT=n/a (no mother-id)")
    print(f"      pop  roster {r_pop/1e6:7.3f}M  vs hh {h_pop/1e6:7.3f}M  "
          f"(d={dpop:.2f}%)")
    print(f"      k/hh roster {r_kph:7.4f}   vs hh {h_kph:7.4f}   "
          f"(d={dkph:.2f}%)   {'OK' if ok else '*** MISMATCH >1% ***'}")
    if not ok:
        print(f"      WARNING {ISO} {year}: aggregates off >1% — investigate before use",
              file=sys.stderr)


if __name__ == "__main__":
    CLEAN.mkdir(exist_ok=True)
    for y in WAVES:
        build(y)
    print("done -> data/clean/roster_bfa_*.parquet")
