"""01m_roster_mex.py — person-level roster + mother assignment for Mexico (ENIGH).

Emits data/clean/roster_mex_{year}.parquet (one row per person). The frozen
hh_mex_*.parquet and the household pipeline are NOT touched.

Reuses 01_ingest_mex.py for ALL file paths / welfare / weight / urban so the
roster's HOUSEHOLD AGGREGATES reproduce hh_mex_{year}.parquet: weight, urban and
hh_welfare are taken from the frozen hh_mex parquet (merged on hhid), and the
person roster is read from the SAME poblacion file the ingest uses. is_child is
age<=17 (the ingest's kid definition), so Σ is_child per hh == hh_mex.n_kids.

Mother assignment, two ways:
  - EXACT  : child -> ENIGH `madre_id` (survey mother line-number), kept only when
             the mother is flagged present in-household (madre_hog==1) and madre_id
             resolves to a co-resident line. Available for 2016 & 2024 (CSV) only.
  - PROB   : a deterministic heuristic BLIND to madre_id (it simulates a survey with
             no mother id), so EXACT vs PROB is an honest validation. For each child
             (age<=17): among co-resident women aged 15-64 with (woman_age -
             child_age) in [14,45], pick the head's spouse / female head first, else
             the woman whose age gap is closest to 27; tie -> lowest line. No
             eligible woman -> UNRESOLVED (-1, held fixed). Identical rule to Egypt.

relate is normalized to {1=head, 2=spouse, 0=other} across waves (ENIGH codes the
spouse as 03/3/E, NOT a 3xx "hijo" code — see value-distribution checks) so the
PROB head/spouse preference works the same everywhere.

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dbfread import DBF

_here = Path(__file__).resolve().parent
_i = _ilu.spec_from_file_location("ingest_mex", str(_here / "01_ingest_mex.py"))
ING = _ilu.module_from_spec(_i)
_i.loader.exec_module(ING)

ROOT = _here.parent
RAW = ROOT / "data" / "raw" / "mex"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap

# per-wave roster spec. relate_map -> {raw_code(str): 1=head/2=spouse}; anything
# else becomes 0. Codes verified against age/sex/line distributions, not assumed.
CSV_ROSTER = {
    2008: {"cfg": ING.WAVES[2008], "mother": False},
    2016: {"cfg": ING.WAVES[2016], "mother": True},
    2024: {"cfg": ING.WAVES[2024], "mother": True},
}
# CSV waves code parentesco 101=head, 201=spouse, 3xx=hijo.
CSV_RELATE = {"101": 1, "201": 2}
DBF_ROSTER = {
    1984: {"cfg": ING.DBF_WAVES[1984], "pob": "enigh1984/poblacion_dbf/POBLA84.dbf",
           "relate": {"J": 1, "E": 2}},   # J=jefe, E=esposa, H=hijo
    1989: {"cfg": ING.DBF_WAVES[1989], "pob": "enigh1989/poblacion_dbf/POBLA89.dbf",
           "relate": {"1": 1, "3": 2}},   # 1=jefe, 3=esposa(100% F), 4=hijo
    2000: {"cfg": ING.DBF_WAVES[2000], "pob": "enigh2000/poblacion_dbf/pobla.dbf",
           "relate": {"01": 1, "03": 2}},  # 01=jefe, 03=esposa(99% F), 04=hijo
}


def _attach_hh(r, year):
    """Bring weight/urban/hh_welfare from the FROZEN hh parquet so per-household
    aggregates match exactly; drop persons whose hh was dropped in the ingest."""
    hh = pd.read_parquet(CLEAN / f"hh_mex_{year}.parquet",
                         columns=["hhid", "weight", "urban", "welfare"])
    hh = hh.rename(columns={"welfare": "hh_welfare"})
    r = r.merge(hh, on="hhid", how="inner", validate="m:1")
    return r


def _mother_blind(r):
    """PROB: mother-id-blind heuristic (children x co-resident women join)."""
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
    return r


def _finish(r, year):
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    r = _attach_hh(r, year)
    r = _mother_blind(r)
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"])
    out = out.reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_mex_{year}.parquet")
    return out


def build_csv(year):
    spec = CSV_ROSTER[year]
    cfg = spec["cfg"]
    pob = pd.read_csv(ING.find_file(cfg["poblacion"]), low_memory=False)
    pob.columns = [c.lower().strip() for c in pob.columns]
    r = pd.DataFrame({
        "hhid": pob.folioviv.astype(str) + "_" + pob.foliohog.astype(str),
        "line": pd.to_numeric(pob.numren, errors="coerce").astype("Int64"),
        "age": pd.to_numeric(pob[cfg["edad"]], errors="coerce"),
        "female": (pd.to_numeric(pob.sexo, errors="coerce") == 2).astype(int),
        "relate": pob.parentesco.astype(str).str.strip().map(CSV_RELATE).fillna(0).astype(int),
    })
    if spec["mother"]:
        mid = pd.to_numeric(pob.madre_id, errors="coerce")
        present = pd.to_numeric(pob.madre_hog, errors="coerce") == 1  # 1=mother in hh
        r["_mid"] = np.where(present & mid.notna() & (mid > 0), mid, np.nan)
    else:
        r["_mid"] = np.nan
    return _resolve_exact(r, year)


def build_dbf(year):
    spec = DBF_ROSTER[year]
    t = DBF(RAW / spec["pob"], char_decode_errors="replace")
    cols = ["FOLIO", "NUM_REN", "PARENTESCO", "EDAD", "SEXO"]
    p = pd.DataFrame([{c: row[c] for c in cols} for row in t])
    r = pd.DataFrame({
        "hhid": p.FOLIO.astype(str),
        "line": pd.to_numeric(p.NUM_REN, errors="coerce").astype("Int64"),
        "age": pd.to_numeric(p.EDAD, errors="coerce"),
        "female": (p.SEXO.astype(str).str.strip() == "2").astype(int),
        "relate": p.PARENTESCO.astype(str).str.strip().map(spec["relate"]).fillna(0).astype(int),
    })
    r["_mid"] = np.nan   # no mother-id in DBF waves -> EXACT unavailable
    return _resolve_exact(r, year)


def _resolve_exact(r, year):
    """EXACT mother = _mid kept only when it resolves to a co-resident line."""
    r = r.dropna(subset=["line", "age"]).copy()
    r["line"] = r.line.astype(int)
    lineset = r.groupby("hhid")["line"].apply(set)
    is_child = r.age <= 17

    def _resolves(row):
        s = lineset.get(row.hhid)
        return bool(s) and (row._mid in s)
    has_mid = r._mid.notna() & (r._mid > 0)
    valid = is_child & has_mid & r.apply(_resolves, axis=1) if has_mid.any() \
        else pd.Series(False, index=r.index)
    r["exact_mother"] = np.where(valid, r._mid, -1).astype(int)
    return _finish(r.drop(columns="_mid"), year)


def _validate(out, year):
    """Roster weighted children-per-hh and population vs the frozen hh parquet."""
    hh = pd.read_parquet(CLEAN / f"hh_mex_{year}.parquet")
    # roster -> per-hh: kids = Σ is_child, members = roster count, w = weight
    g = out.groupby("hhid").agg(r_kids=("is_child", "sum"),
                                r_mem=("line", "size"),
                                w=("weight", "first")).reset_index()
    rk = np.average(g.r_kids, weights=g.w)
    rpop = (g.w * g.r_mem).sum() / 1e6
    hk = np.average(hh.n_kids, weights=hh.weight)
    hpop = (hh.weight * hh.n_members).sum() / 1e6
    # roster members vs hh n_members per household (should be ~equal)
    cmp = g.merge(hh[["hhid", "n_members", "n_kids"]], on="hhid", how="inner")
    mem_mis = (cmp.r_mem != cmp.n_members).mean()
    kid_mis = (cmp.r_kids != cmp.n_kids).mean()
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag_kids = "" if abs(rk - hk) / max(hk, 1e-9) < 0.01 else "  <<KIDS>1% OFF"
    flag_pop = "" if abs(rpop - hpop) / max(hpop, 1e-9) < 0.01 else "  <<POP>1% OFF"
    print(f"{year}: persons {len(out):>7,} | hh {len(g):>6,} | "
          f"kids/hh roster {rk:.3f} vs hh {hk:.3f}{flag_kids} | "
          f"pop {rpop:.2f}M vs {hpop:.2f}M{flag_pop}")
    print(f"        EXACT-linked {ex/nk*100:5.1f}% | PROB-linked {pr/nk*100:5.1f}% | "
          f"female {out.female.mean():.3f} | per-hh member-mismatch {mem_mis:.2%} "
          f"kid-mismatch {kid_mis:.2%}")


def build(year):
    if year in CSV_ROSTER:
        out = build_csv(year)
    elif year in DBF_ROSTER:
        out = build_dbf(year)
    else:
        raise ValueError(f"no roster spec for {year}")
    _validate(out, year)
    return out


if __name__ == "__main__":
    _i = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
    RUN = _ilu.module_from_spec(_i); _i.loader.exec_module(RUN)
    waves = list(RUN.COUNTRIES["mex"]["waves"])
    only = [int(a) for a in sys.argv[1:]] or waves
    for y in only:
        build(y)
    print("done -> data/clean/roster_mex_*.parquet")
