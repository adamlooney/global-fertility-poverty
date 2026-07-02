"""01m_roster_mli.py — person-level roster + mother assignment for Mali (WAEMU EHCVM).

Emits data/clean/roster_mli_{year}.parquet (one row per resident person) for every
wave in runner.COUNTRIES['mli']['waves'] (2018, 2021). hh_mli_*.parquet is NOT
touched (the frozen household files / results stay valid).

File paths, welfare, weight, urban, and the kid definition are taken EXACTLY from
code/01_ingest_ehcvm.py (Mali's authoritative ingest — there is no 01_ingest_mli.py;
MLI is one of the five EHCVM countries built by the shared script), so this roster's
household aggregates (weighted population, weighted kids/hh) reproduce hh_mli_{year}.

Mother assignment:
  - EXACT : the EHCVM harmonized individual file carries NO mother line-number, so
            exact_mother = -1 for every person in every wave (PROB-only country).
  - PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py). For each
            child (age<=17): among co-resident women aged 15-64 with
            (woman_age - child_age) in [14,45], pick the head's spouse / female head
            first (lien in {1,2}), else the woman whose age gap is closest to 27;
            tie -> lowest line. No eligible woman -> UNRESOLVED (-1, held fixed).

EHCVM coding (verified against value labels + cross-tabs, both waves):
  sexe : 1=Masculin, 2=Féminin  -> female = (sexe == 2)
  lien : 1=Chef de ménage (head), 2=Conjoint (spouse), ...  -> head/spouse = {1,2}
  resid: resident flag (harmonized file already keeps resid==1 only)
  numind: person line number within household

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(0-17), is_child14(0-14), exact_mother (-1 here), prob_mother (line# or -1).
"""
import glob
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)

ROOT = _here.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "clean"
ISO = "mli"
WAVES = list(RUN.COUNTRIES[ISO]["waves"])
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap
FEMALE_CODE = 2                          # sexe: 2 = Féminin


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _find(year, stem):
    d = RAW / ISO / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_{stem}_*{ISO}{year}.dta")) or \
        sorted(d.glob(f"ehcvm_{stem}_{ISO}{year}.dta"))
    if not hits:
        raise FileNotFoundError(f"{ISO} {year}: no ehcvm_{stem} file in {d}")
    return hits[0]


def build(year):
    # ---- household frame: weight / urban / welfare, EXACTLY as 01_ingest_ehcvm.py
    w = pd.read_stata(_find(year, "welfare"), convert_categoricals=False)
    base = pd.DataFrame({
        "weight": _num(w.hhweight).to_numpy(),
        "hh_welfare": (_num(w.pcexp) * _num(w.hhsize)).to_numpy(),
        "urban": (_num(w.milieu) == 1).astype(int).to_numpy()},
        index=w.hhid.astype(str).str.strip())

    # ---- person roster: resident members, age capped at 120 (matches ingest)
    ind = pd.read_stata(_find(year, "individu"), convert_categoricals=False,
                        columns=["hhid", "numind", "age", "sexe", "lien", "resid"])
    ind = ind[_num(ind.resid).fillna(1) == 1].copy()
    r = pd.DataFrame({
        "hhid": ind.hhid.astype(str).str.strip(),
        "line": _num(ind.numind).astype("Int64"),
        "age": _num(ind.age).where(lambda a: a <= 120, np.nan),
        "female": (_num(ind.sexe) == FEMALE_CODE).astype(int),
        "relate": _num(ind.lien)})
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    r = r.merge(base, left_on="hhid", right_index=True, how="inner")

    # ---- EXACT: no mother-id in EHCVM -> always unresolved
    r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical to Egypt) via kids x women join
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
    r["prob_mother"] = np.where(r.is_child.eq(1),
                                r.prob_mother.fillna(-1), -1).astype(int)

    r["line"] = r.line.astype("Int64")
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"])
    out = out[(out.weight > 0) & (out.hh_welfare >= 0)].reset_index(drop=True)
    out.to_parquet(OUT / f"roster_{ISO}_{year}.parquet")
    return out


def verify(year, out):
    """Weighted pop + kids/hh from roster vs hh_{iso}_{year}.parquet (target <=1%)."""
    hh = pd.read_parquet(OUT / f"hh_{ISO}_{year}.parquet")
    # household aggregates from the roster
    hr = out.groupby("hhid").agg(weight=("weight", "first"),
                                 n_members=("line", "size"),
                                 n_kids=("is_child", "sum")).reset_index()
    pop_r = float((hr.weight * hr.n_members).sum())
    kph_r = float(np.average(hr.n_kids, weights=hr.weight))
    pop_h = float((hh.weight * hh.n_members).sum())
    kph_h = float(np.average(hh.n_kids, weights=hh.weight))
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(pop_r - pop_h) / pop_h * 100
    dkph = abs(kph_r - kph_h) / kph_h * 100
    flag = "OK" if (dpop <= 1.0 and dkph <= 1.0) else "**MISMATCH**"
    print(f"{year}: {len(out):>7,} persons | hh {len(hr):>5,} | female "
          f"{out.female.mean():.2f} | PROB-linked {pr/nk*100:4.1f}%")
    print(f"      pop roster {pop_r/1e6:7.3f}M vs hh {pop_h/1e6:7.3f}M (d={dpop:.2f}%) | "
          f"kids/hh roster {kph_r:.4f} vs hh {kph_h:.4f} (d={dkph:.2f}%)  {flag}")
    return dpop <= 1.0 and dkph <= 1.0


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ok = True
    for y in WAVES:
        o = build(y)
        ok &= verify(y, o)
    print("done -> data/clean/roster_mli_*.parquet" +
          ("" if ok else "  [VERIFY FAILED]"))
