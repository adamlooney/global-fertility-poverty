"""01m_roster_rwa.py — person-level roster + mother assignment for Rwanda (EICV).

Emits data/clean/roster_rwa_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household files / HH results stay valid).

Source of truth for file paths / welfare / weight / urban / kid-counts is
code/01_ingest_rwa.py; this script reuses the SAME person rosters it builds from
and merges welfare/weight/urban back from the already-built hh_rwa_{year}.parquet
so household aggregates (n_members, n_kids) reproduce that file exactly.

Mother assignment, two ways (mirrors 01m_roster_egy.py):
  - EXACT : child -> the survey's own mother line-number, kept only when the
            mother is flagged present and the id resolves to a co-resident person.
            Available only for EICV1 2000 (S1Q18/S1Q19). EICV5 2016 and EICV7 2023
            person files carry only "mother still alive" (s1q15), NOT a mother
            line-id -> exact_mother = -1 for those waves.
  - PROB  : a deterministic heuristic that is BLIND to the mother id (so EXACT vs
            PROB is an honest validation). For each child (age<=17): among
            co-resident women aged 15-64 with (woman_age - child_age) in [14,45],
            pick the head's spouse / female head first, else the woman whose age
            gap is closest to 27; tie -> lowest line. No eligible woman ->
            UNRESOLVED (-1, held fixed downstream).

Confirmed variable meanings (no value labels in the 2000 .sav, so verified by
value-distribution; 2016/2023 confirmed by label + distribution):
  sex     female code = 2 (resolved mothers 99% code 2; spouses 99-100% code 2).
  relate  1 = head, 2 = spouse, 3 = child (head oldest & male-skewed; spouse
          ~all female; child mean age ~11).

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "rwa"
CLEAN = ROOT / "data" / "clean"

WAVES = [2000, 2016, 2023]
FEMALE = 2                      # confirmed by distribution (see module docstring)
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27
HEAD_SPOUSE = [1, 2]           # relate codes preferred as mother (female head / spouse)

# person files for 2016/2023 (same as 01_ingest_rwa.FILES, person element)
PERSON = {
    2016: RAW / "eicv2016" / "cs_S1_S2_S3_S4_S6A_S6E_Person.dta",
    2023: RAW / "eicv2023" / "Cross_Section"
          / "CS_S0_S1_S2_S3_S4_S6A_S6B_S6C_Person.dta",
}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _clean_age(a):
    # match 01_ingest_rwa: ages > 120 -> NaN (so n_members / n_kids reproduce)
    return _num(a).where(lambda x: x <= 120, np.nan)


def _read_person(year):
    """Return person frame with columns hhid(str key), line, age, female, relate,
    exact_mother(raw line# or NaN) — built EXACTLY the way 01_ingest_rwa keys
    households (so a groupby(hhid) reproduces hh_rwa_{year})."""
    if year == 2000:
        df, _ = pyreadstat.read_sav(
            str(RAW / "eicv2000" / "Data" / "s1_demographics.sav"),
            usecols=["KEY", "ID", "S1Q1", "S1Q2", "S1Q3A", "S1Q18", "S1Q19"])
        hhid = _num(df.KEY).astype("Int64").astype(str)        # == _kstr(KEY)
        line = _num(df.ID)
        p = pd.DataFrame({
            "hhid": hhid,
            "line": line,
            "age": _clean_age(df.S1Q3A),
            "female": (_num(df.S1Q1) == FEMALE).astype(int),
            "relate": _num(df.S1Q2),
        })
        # EXACT mother id: present-flag S1Q18==1 and a positive line-number S1Q19
        present = _num(df.S1Q18) == 1
        mid = _num(df.S1Q19)
        p["mother_raw"] = np.where(present & mid.notna() & (mid > 0), mid, np.nan)
    else:
        df = pd.read_stata(PERSON[year], convert_categoricals=False,
                           columns=["hhid", "s1q1", "s1q2", "s1q3y"])
        p = pd.DataFrame({
            "hhid": df.hhid.astype("Int64").astype(str),       # == ingest key
            "line": np.arange(1, len(df) + 1),                 # provisional; reset per hh below
            "age": _clean_age(df.s1q3y),
            "female": (_num(df.s1q1) == FEMALE).astype(int),
            "relate": _num(df.s1q2),
        })
        p["mother_raw"] = np.nan                                # no mother-id in 2016/23
        # assign a stable within-household line number (no person id in these files)
        p["line"] = p.groupby("hhid").cumcount() + 1
    p["is_child"] = (p.age <= 17).astype(int)
    p["is_child14"] = (p.age <= 14).astype(int)
    return p


def build(year):
    p = _read_person(year)

    # ---- household covariates from the authoritative, already-built hh file
    hh = pd.read_parquet(CLEAN / f"hh_rwa_{year}.parquet")[
        ["hhid", "weight", "urban", "welfare"]].rename(columns={"welfare": "hh_welfare"})
    hh["hhid"] = hh.hhid.astype(str)
    r = p.merge(hh, on="hhid", how="inner")    # keep only persons in scored households

    # ---- EXACT: survey mother line-number, kept only if it resolves to a
    #             co-resident person in the SAME (scored) household
    pnset = r.groupby("hhid")["line"].apply(lambda s: set(s.dropna().astype(float)))

    def _resolves(row):
        s = pnset.get(row.hhid)
        return bool(s) and (float(row.mother_raw) in s)

    has_mid = r.is_child.eq(1) & r.mother_raw.notna()
    valid = has_mid & r.apply(lambda x: _resolves(x) if x.is_child == 1
                              and pd.notna(x.mother_raw) else False, axis=1)
    r["exact_mother"] = np.where(valid, _num(r.mother_raw), -1).astype(int)

    # ---- PROB: mother-id-blind heuristic (children x co-resident women join)
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin(HEAD_SPOUSE).astype(int)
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
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_rwa_{year}.parquet")
    return out


def verify(year, out):
    """weighted pop + kids/hh from the roster vs hh_rwa_{year}.parquet (<=~1%)."""
    hh = pd.read_parquet(CLEAN / f"hh_rwa_{year}.parquet")
    # roster aggregates per household
    agg = out.groupby("hhid").agg(weight=("weight", "first"),
                                  n_members=("line", "size"),
                                  n_kids=("is_child", "sum")).reset_index()
    rp = float((agg.weight * agg.n_members).sum())
    rk = float(np.average(agg.n_kids, weights=agg.weight))
    hp = float((hh.weight * hh.n_members).sum())
    hk = float(np.average(hh.n_kids, weights=hh.weight))
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dp, dk = abs(rp / hp - 1), abs(rk / hk - 1)
    ok = "OK" if (dp <= 0.01 and dk <= 0.01) else "** MISMATCH **"
    print(f"{year}: {len(out):>7,} persons in {len(agg):>6,} hh | "
          f"pop roster {rp/1e6:5.2f}M vs hh {hp/1e6:5.2f}M (d={dp*100:.2f}%) | "
          f"kids/hh roster {rk:.3f} vs hh {hk:.3f} (d={dk*100:.2f}%) {ok}")
    print(f"        children {nk:>6,} | EXACT-linked "
          f"{(ex/nk*100 if nk else 0):4.1f}% | PROB-linked "
          f"{(pr/nk*100 if nk else 0):4.1f}% | female {out.female.mean():.2f}")
    return dp <= 0.01 and dk <= 0.01


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or WAVES
    allok = True
    for y in only:
        out = build(y)
        allok &= verify(y, out)
    print("done -> data/clean/roster_rwa_*.parquet"
          + ("" if allok else "  (CHECK MISMATCH flags above)"))


if __name__ == "__main__":
    main()
