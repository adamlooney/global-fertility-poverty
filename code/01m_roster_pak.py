"""01m_roster_pak.py — person-level roster + mother assignment for Pakistan (HIES/PIHS).

Emits data/clean/roster_pak_{year}.parquet (one row per roster person) for EVERY wave
in runner.COUNTRIES['pak']['waves'] = [1991, 2004, 2010, 2015, 2018, 2024]. The frozen
hh_pak_*.parquet household files are NOT touched (the base household files / results
stay valid).

File paths, the hhid key, the roster membership rule, and the kid definition mirror
code/01_ingest_pak.py (Pakistan's authoritative ingest) EXACTLY, so this roster's
household aggregates (weighted population, weighted kids/hh, per-hh n_members/n_kids)
reproduce hh_pak_{year}.parquet. weight / urban / hh_welfare are then taken per
household FROM the frozen hh_pak_{year}.parquet (read-only, inner-joined on hhid), so
they are identical to the pipeline by construction. (The ingest builds welfare from
item-level files, not the roster; only n_members/n_kids/urban/weight come off the
roster, and those reproduce exactly — verified, 0 mismatch on 2004/1991/2024.)

hhid construction (matches the ingest):
  2004-2024 : hhid = _num(hhcode) -> Int64 -> str   (hh parquet keys are str)
  1991      : hhid = _num(hid)    -> Int64           (hh parquet key is Int64)

Roster membership (matches the ingest's _roster / ingest_1991):
  2004-2024 : ALL roster rows are kept (the ingest applies NO present/absent filter and
              NO age cap; n_members = group size, n_kids = (age<=17).sum()).
  1991      : memb==1 only, age capped at <=120 (exactly ingest_1991's f01a handling).

Mother assignment, two ways:
  EXACT : the survey's own mother line-number (idc of the mother), kept only when it
          resolves to a co-resident person's idc. Present 2010+ only:
            2010 sbq09 ("mother idc"; idc scheme 1..n),
            2015 s1aq10, 2018 s1aq10 ("idc of person's mother"; idc scheme 51..),
            2024 s1aq09 ("id code of mother"; idc scheme 51..).
          Codes 98/99 are sentinels (mother dead / not a household member) -> dropped.
          1991 (PIHS f01a) and 2004 (sec_b0) carry NO mother line-number -> exact_mother
          = -1 there, so the EXACT *chain* is infeasible for pak (1991/2004 in the
          chain); 02b reports it HH+PROB only, with PROB-vs-EXACT agreement on the
          four waves (2010/2015/2018/2024) that carry both.
  PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py). For each
          child (age<=17): among co-resident women aged 15-64 with (woman_age -
          child_age) in [14,45], prefer the head's spouse / female head (relate in
          {1,2}), else the woman whose age gap is closest to 27; tie -> lowest line.
          No eligible woman -> -1 (held fixed, not silently assigned).

Verified coding (variable labels + value distributions, every wave):
  sex   : 1=male, 2=female  -> female = (sex == 2)
          2004 sbq01, 2010 sbq03, 2015 s1aq04, 2018 s1aq04, 2024 s1aq03.
  relate: 1=head/self, 2=spouse/husband-wife, 3=son/daughter, ...  -> head/spouse={1,2}
          2004 sbq03, 2010 sbq02, 2015 s1aq02, 2018 s1aq02, 2024 s1aq02.
  age   : completed years. 2004 sbq04, 2010/2015/2018 age, 2024 s1aq51, 1991 agey.
  line  : idc (2004-2024); pid (1991).

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1), prob_mother(line# or -1).
"""
import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)

ROOT = _here.parent
RAW = ROOT / "data" / "raw" / "pak"
CLEAN = ROOT / "data" / "clean"
ISO = "pak"
WAVES = list(RUN.COUNTRIES[ISO]["waves"])
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap
MOM_SENTINEL = {98, 99}                   # mother dead / not a household member


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------------------
# Per-wave HIES specs (2004-2024). Each mirrors 01_ingest_pak.py: the roster
# file path, the hhcode key, and the age/sex/relate/line/mother variables.
# `mother` is None for waves with no survey mother-id (PROB-only).
#   path, hhkey, line, age, sex, relate, mother
# ---------------------------------------------------------------------------
HIES = {
    2004: dict(path="hies2004/sec_b0.dta", hhkey="hhcode", line="msno",
               age="sbq04", sex="sbq01", relate="sbq03", mother=None),
    2010: dict(path="hies2010/data in stata/plist.dta", hhkey="hhcode", line="idc",
               age="age", sex="sbq03", relate="sbq02", mother="sbq09"),
    2015: dict(path="hies2015/data_stata_2015-16/plist.dta", hhkey="hhcode",
               line="idc", age="age", sex="s1aq04", relate="s1aq02", mother="s1aq10"),
    2018: dict(path="hies2018/data_in_stata/plist.dta", hhkey="hhcode", line="idc",
               age="age", sex="s1aq04", relate="s1aq02", mother="s1aq10"),
    2024: dict(path="hies2024/Stata data/plist_roster.dta", hhkey="hhcode",
               line="idc", age="s1aq51", sex="s1aq03", relate="s1aq02",
               mother="s1aq09"),
}


def _read_hies(year):
    """Person roster for a HIES wave (2004-2024). Keeps ALL rows (no present filter,
    no age cap) so n_members / n_kids reproduce the ingest. hhid = _num(hhcode) ->
    Int64 -> str (the hh parquet key)."""
    c = HIES[year]
    cols = [c["hhkey"], c["line"], c["age"], c["sex"], c["relate"]]
    if c["mother"]:
        cols.append(c["mother"])
    df = pd.read_stata(RAW / c["path"], convert_categoricals=False, columns=cols)
    hhid = _num(df[c["hhkey"]]).astype("Int64").astype(str)
    mom = _num(df[c["mother"]]) if c["mother"] else pd.Series(np.nan, index=df.index)
    return pd.DataFrame({
        "hhid": hhid.to_numpy(),
        "line": _num(df[c["line"]]).to_numpy(),
        "age": _num(df[c["age"]]).to_numpy(),                    # no <=120 cap (ingest)
        "female": (_num(df[c["sex"]]) == 2).astype(int).to_numpy(),
        "relate": _num(df[c["relate"]]).to_numpy(),
        "mother_raw": mom.to_numpy(),
    })


def _read_hies1996():
    """Person roster for HIES 1996-97 (SPSS S2_roster.sav). hhid = pcode, line = mno,
    age = s2q5, sex s2q4 (1=m,2=f), relate s2q2 (1=head,2=spouse,3=child). All roster
    rows kept (matches ingest_1996). No survey mother-id -> mother_raw = NaN (PROB-only)."""
    import pyreadstat
    B = RAW / "hies1996" / "HIES 1996-97"
    df, _ = pyreadstat.read_sav(str(B / "S2_roster/S2_roster.sav"),
                                usecols=["pcode", "mno", "s2q5", "s2q4", "s2q2"])
    return pd.DataFrame({
        "hhid": df.pcode.astype("int64").astype(str).to_numpy(),
        "line": _num(df.mno).to_numpy(),
        "age": _num(df.s2q5).where(lambda x: x <= 120).to_numpy(),
        "female": (_num(df.s2q4) == 2).astype(int).to_numpy(),     # 1=male 2=female
        "relate": _num(df.s2q2).to_numpy(),                        # 1=head 2=spouse 3=child
        "mother_raw": np.nan,
    })


def _read_pihs1991():
    """Person roster for PIHS 1991, mirroring 01_ingest_pak.ingest_1991: f01a.dta,
    member filter memb==1, age agey capped <=120, hhid = _num(hid) -> Int64. No
    survey mother-id -> mother_raw = NaN (PROB-only)."""
    base = RAW / "pihs1991" / "converted"
    r = pd.read_stata(base / "f01a.dta", convert_categoricals=False,
                      columns=["hid", "pid", "sex", "rel", "agey", "memb"])
    r = r[_num(r.memb) == 1].copy()                              # member filter (ingest)
    age = _num(r.agey).where(lambda x: x <= 120)                 # <=120 cap (ingest)
    return pd.DataFrame({
        "hhid": r.hid.astype("Int64").to_numpy(),               # Int64 key (hh parquet)
        "line": _num(r.pid).to_numpy(),
        "age": age.to_numpy(),
        "female": (_num(r.sex) == 2).astype(int).to_numpy(),    # 1=male 2=female
        "relate": _num(r.rel).to_numpy(),                       # 1=head 2=spouse 3=child
        "mother_raw": np.nan,
    })


def build(year):
    r = (_read_pihs1991() if year == 1991 else
         _read_hies1996() if year == 1996 else _read_hies(year))
    r["is_child"] = (r.age <= 17).astype(int)        # NaN age -> False (matches ingest)
    r["is_child14"] = (r.age <= 14).astype(int)

    # ---- weight / urban / hh_welfare from the frozen hh parquet (read-only) ----
    hh = pd.read_parquet(CLEAN / f"hh_{ISO}_{year}.parquet")
    hh = hh.assign(hhid=hh.hhid.astype(str))         # parquet key as str for the join
    r["hhid"] = r.hhid.astype(str)
    r = r.merge(hh[["hhid", "weight", "urban", "welfare"]]
                .rename(columns={"welfare": "hh_welfare"}),
                on="hhid", how="inner")              # inner: drop persons whose hh was
    # dropped by the ingest (weight<=0 / size 0 / welfare<0); keeps aggregates aligned.

    # ---- EXACT: survey mother idc, kept only if it resolves to a co-resident idc ----
    mr = _num(r.mother_raw)
    has_id = mr.notna() & (mr > 0) & ~mr.isin(MOM_SENTINEL)
    if has_id.any():
        lines_by_hh = r.groupby("hhid")["line"].apply(
            lambda s: set(int(x) for x in s.dropna()))
        def _resolves(row):
            s = lines_by_hh.get(row.hhid)
            return bool(s) and (int(row.mother_raw) in s)
        valid = r.is_child.eq(1) & has_id & r.apply(
            lambda row: _resolves(row) if (row.is_child == 1 and
                                           pd.notna(row.mother_raw) and
                                           row.mother_raw > 0 and
                                           int(row.mother_raw) not in MOM_SENTINEL)
            else False, axis=1)
        r["exact_mother"] = np.where(valid, mr, -1).astype(int)
    else:
        r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical to Egypt) ----
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin([1, 2]).astype(int)        # head/spouse first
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

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]) \
        .reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_{ISO}_{year}.parquet")
    return out


def verify(year, out):
    """Weighted pop + kids/hh from roster vs hh_{iso}_{year}.parquet (target <=1%);
    also per-hh n_members/n_kids mismatch counts (must be 0 by construction)."""
    hh = pd.read_parquet(CLEAN / f"hh_{ISO}_{year}.parquet")
    hh = hh.assign(hhid=hh.hhid.astype(str))
    hr = out.groupby("hhid").agg(weight=("weight", "first"),
                                 n_members=("line", "size"),
                                 n_kids=("is_child", "sum")).reset_index()
    pop_r = float((hr.weight * hr.n_members).sum())
    kph_r = float(np.average(hr.n_kids, weights=hr.weight))
    pop_h = float((hh.weight * hh.n_members).sum())
    kph_h = float(np.average(hh.n_kids, weights=hh.weight))
    cmp = hr.merge(hh[["hhid", "n_members", "n_kids"]],
                   on="hhid", how="outer", suffixes=("_r", "_p"))
    both = cmp.dropna(subset=["n_members_r", "n_members_p"])
    mem_mm = int((both.n_members_r != both.n_members_p).sum())
    kid_mm = int((both.n_kids_r != both.n_kids_p).sum())
    only_r = int(cmp.n_members_p.isna().sum())
    only_p = int(cmp.n_members_r.isna().sum())
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(pop_r - pop_h) / pop_h * 100
    dkph = abs(kph_r - kph_h) / kph_h * 100
    ok = (dpop <= 1.0 and dkph <= 1.0 and mem_mm == 0 and kid_mm == 0)
    flag = "OK" if ok else "**MISMATCH**"
    exs = "PROB-only (no survey mother-id)" if ex == 0 else f"{ex/max(nk,1)*100:4.1f}%"
    print(f"{year}: {len(out):>8,} persons | hh {len(hr):>6,} | female "
          f"{out.female.mean():.2f} | EXACT-linked {exs} | PROB-linked "
          f"{pr/max(nk,1)*100:4.1f}%")
    print(f"      pop roster {pop_r/1e6:8.3f}M vs hh {pop_h/1e6:8.3f}M (d={dpop:.3f}%) | "
          f"kids/hh roster {kph_r:.4f} vs hh {kph_h:.4f} (d={dkph:.3f}%)  {flag}")
    print(f"      per-hh n_members mismatch {mem_mm} | n_kids mismatch {kid_mm} | "
          f"hh only-in-roster {only_r} only-in-hh {only_p}")
    return ok


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or WAVES
    ok = True
    for y in only:
        o = build(y)
        ok &= verify(y, o)
    print("done -> data/clean/roster_pak_*.parquet" +
          ("" if ok else "  [VERIFY FAILED]"))


if __name__ == "__main__":
    main()
