"""01m_roster_sen.py — person-level roster + mother assignment for Senegal (WAEMU EHCVM).

Emits data/clean/roster_sen_{year}.parquet (one row per resident person). The frozen
household files (data/clean/hh_sen_{year}.parquet) and the HH pipeline are NOT touched.

Source + household identity follow code/01_ingest_ehcvm.py EXACTLY so the roster's
household aggregates reproduce hh_sen_{year}.parquet:
  ehcvm_welfare_sen{yyyy}.dta   hhid, hhweight (=weight), hhsize, milieu (1=urban
                                2=rural), pcexp (official per-capita welfare).
                                hh_welfare = pcexp x hhsize (the official aggregate).
  ehcvm_individu_sen{yyyy}.dta  hhid, numind (=line), age, sexe, lien (=relate),
                                resid (1 = resident member).
  Resident filter: _num(resid).fillna(1)==1 ; age>120 -> NaN ; kids = age<=17 — all
  identical to the ingest, so weighted population and kids/hh match the HH file.

EHCVM variable-label sets are stored under SWAPPED names in the .dta metadata (verified
against the value labels): the set labelled `s01q01` holds the SEX codes (1=Masculin,
2=Feminin) and `s01q02` holds the RELATIONSHIP codes (1=head, 2=spouse, 3=child, ...).
So female = (sexe==2) and relate = lien with head=1/spouse=2 (matches the Egypt template).

Mother assignment, two ways:
  - EXACT : EHCVM individu carries NO mother line-number (identical structure to BFA;
            probed for sen, none present), so exact_mother = -1 for every person.
  - PROB  : the SAME mother-id-blind heuristic as Egypt. For each child (age<=17):
            among co-resident women aged 15-64 with (woman_age - child_age) in [14,45],
            pick the head's spouse / female head first, else the woman whose age gap is
            closest to 27; tie -> lowest line. No eligible woman -> UNRESOLVED (-1,
            held fixed, not silently assigned).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare, is_child(0-17),
is_child14(0-14), exact_mother (always -1 here), prob_mother (line# or -1).
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap

# waves come from the runner so this stays in lockstep with the rest of the pipeline
_r = _ilu.spec_from_file_location("runner", str(Path(__file__).resolve().parent / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)
WAVES = list(RUN.COUNTRIES["sen"]["waves"])


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _find(stem, year):
    d = RAW / "sen" / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_{stem}_*sen{year}.dta")) or \
        sorted(d.glob(f"ehcvm_{stem}_sen{year}.dta"))
    if not hits:
        raise FileNotFoundError(f"sen {year}: no ehcvm_{stem} file in {d}")
    return hits[0]


def build(year):
    # ---- households (welfare file = the HH-identity source used by the ingest)
    w = pd.read_stata(_find("welfare", year), convert_categoricals=False)
    hh = pd.DataFrame({
        "hhid": w.hhid.astype(str).str.strip(),
        "weight": _num(w.hhweight).to_numpy(),
        "hh_welfare": (_num(w.pcexp) * _num(w.hhsize)).to_numpy(),
        "urban": (_num(w.milieu) == 1).astype(int).to_numpy(),
    })

    # ---- persons (resident roster; same filters as the ingest)
    ind = pd.read_stata(_find("individu", year), convert_categoricals=False,
                        columns=["hhid", "numind", "age", "sexe", "lien", "resid"])
    ind = ind[_num(ind.resid).fillna(1) == 1].copy()
    r = pd.DataFrame({
        "hhid": ind.hhid.astype(str).str.strip(),
        "line": _num(ind.numind),
        "age": _num(ind.age).where(lambda a: a <= 120, np.nan),
        "female": (_num(ind.sexe) == 2).astype(int),   # 1=Masculin, 2=Feminin
        "relate": _num(ind.lien),                       # 1=head, 2=spouse, 3=child ...
    })
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)

    # inner-join persons to households (matches the ingest's how="inner")
    r = r.merge(hh, on="hhid", how="inner")

    # ---- EXACT: EHCVM has no mother line-number -> -1 for everyone
    r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (children x co-resident women join)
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
    out.to_parquet(CLEAN / f"roster_sen_{year}.parquet")

    _verify(out, year)
    return out


def _verify(out, year):
    """Weighted children-per-hh and weighted population from the roster must match
    hh_sen_{year}.parquet within ~1% (it is the SAME source + filters)."""
    hhp = pd.read_parquet(CLEAN / f"hh_sen_{year}.parquet")
    # roster -> per-household: weight is constant within hhid (came from welfare)
    g = out.groupby("hhid").agg(weight=("weight", "first"),
                                n_members=("line", "size"),
                                n_kids=("is_child", "sum"))
    r_pop = float((g.weight * g.n_members).sum())
    r_kph = float(np.average(g.n_kids, weights=g.weight))
    h_pop = float((hhp.weight * hhp.n_members).sum())
    h_kph = float(np.average(hhp.n_kids, weights=hhp.weight))
    dpop = abs(r_pop - h_pop) / h_pop * 100
    dkph = abs(r_kph - h_kph) / h_kph * 100
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag = "OK" if (dpop < 1 and dkph < 1) else "*** MISMATCH ***"
    print(f"{year}: {len(out):>7,} persons in {len(g):,} hh | "
          f"pop {r_pop/1e6:6.3f}M vs hh {h_pop/1e6:6.3f}M ({dpop:.2f}%) | "
          f"kids/hh {r_kph:.3f} vs hh {h_kph:.3f} ({dkph:.2f}%) | "
          f"PROB-linked {pr/nk*100:4.1f}% | female {out.female.mean():.2f} | {flag}")


if __name__ == "__main__":
    for y in WAVES:
        build(y)
    print("done -> data/clean/roster_sen_*.parquet")
