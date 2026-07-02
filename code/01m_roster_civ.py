"""01m_roster_civ.py — person-level roster + mother assignment for Côte d'Ivoire.

Emits data/clean/roster_civ_{year}.parquet (one row per person) for EVERY wave in
03_run_phase1.COUNTRIES['civ']['waves'] = [1985, 1986, 1987, 2018, 2021]. The frozen
hh_civ_*.parquet household files are NOT touched.

Two survey systems, two reads (each MIRRORS its ingest so household aggregates match
hh_civ_{year}.parquet exactly):
  CILSS 1985/86/87 (01_ingest_civ_cilss.py): roster = f01a.dta, member filter memb==1,
      key = clust_nh, age = agey (capped <=120), sex label "1-MALE 2-FEMALE" -> female=
      (sex==2), relate = rel (1=head, 2=spouse, 3=child — verified by sex/age means).
  EHCVM 2018/2021 (01_ingest_ehcvm.py): roster = ehcvm_individu_*civ{yr}.dta, resident
      filter resid==1, key = hhid (str-stripped), age = age (capped <=120), sexe 1=M 2=F
      -> female=(sexe==2), relate = lien (1=head, 2=spouse, 3=child — verified by
      sex/age distributions), line = numind.

Mother assignment:
  EXACT : NEITHER CILSS nor EHCVM carries a survey mother line-number (no parent-id
          variable in either system), so exact_mother = -1 for ALL waves -> the EXACT
          chain is infeasible for CIV (HH + PROB only).
  PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py). For each
          child (age<=17): among co-resident women aged 15-64 with (woman_age -
          child_age) in [14,45], prefer the head's spouse / female head (relate in
          {1,2}), else the woman whose age gap is closest to 27; tie -> lowest line.
          No eligible woman -> -1 (held fixed, not silently assigned).

urban / weight / hh_welfare are taken per-household from the already-built
hh_civ_{year}.parquet (read-only) so they match the frozen pipeline by construction;
age / female / relate / is_child / mother columns are derived from the source roster.
sum(is_child) per hhid is then verified against the parquet's n_kids (step 2).

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(-1), prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "civ"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap

# 03_run_phase1.COUNTRIES['civ']['waves']
WAVES = [1985, 1986, 1987, 2018, 2021]
CILSS = {1985, 1986, 1987}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _read_cilss(year):
    """Person roster for a CILSS wave, mirroring 01_ingest_civ_cilss.ingest."""
    base = RAW / f"cilss{year}" / "converted"
    r = pd.read_stata(base / "f01a.dta", convert_categoricals=False,
                      columns=["clust", "nh", "pid", "sex", "rel", "agey", "memb"])
    r = r[_num(r.memb) == 1].copy()
    hhid = (r.clust.astype("Int64").astype(str) + "_"
            + r.nh.astype("Int64").astype(str))
    # age capped <=120 exactly as the ingest's `.where(lambda x: x <= 120)`
    age = _num(r.agey).where(lambda x: x <= 120)
    return pd.DataFrame({
        "hhid": hhid.to_numpy(),
        "line": _num(r.pid).to_numpy(),
        "age": age.to_numpy(),
        "female": (_num(r.sex) == 2).astype(int).to_numpy(),   # "1-MALE 2-FEMALE"
        "relate": _num(r.rel).to_numpy(),
    })


def _read_ehcvm(year):
    """Person roster for an EHCVM wave, mirroring 01_ingest_ehcvm.ingest."""
    d = RAW / f"ehcvm{year}"
    hits = sorted(d.glob(f"ehcvm_individu_*civ{year}.dta")) or \
        sorted(d.glob(f"ehcvm_individu_civ{year}.dta"))
    ind = pd.read_stata(str(hits[0]), convert_categoricals=False,
                        columns=["hhid", "numind", "sexe", "age", "lien", "resid"])
    ind = ind[_num(ind.resid).fillna(1) == 1].copy()   # resident filter (ingest)
    age = _num(ind.age).where(lambda a: a <= 120)       # same <=120 cap
    return pd.DataFrame({
        "hhid": ind.hhid.astype(str).str.strip().to_numpy(),
        "line": _num(ind.numind).to_numpy(),
        "age": age.to_numpy(),
        "female": (_num(ind.sexe) == 2).astype(int).to_numpy(),   # 1=M 2=F
        "relate": _num(ind.lien).to_numpy(),
    })


def build(year):
    r = _read_cilss(year) if year in CILSS else _read_ehcvm(year)
    r["is_child"] = (r.age <= 17).astype(int)     # NaN age -> False (matches ingest)
    r["is_child14"] = (r.age <= 14).astype(int)

    # urban / weight / hh_welfare from the frozen hh parquet (read-only)
    hh = pd.read_parquet(CLEAN / f"hh_civ_{year}.parquet")
    hh["hhid"] = hh.hhid.astype(str)
    r["hhid"] = r.hhid.astype(str)
    r = r.merge(hh[["hhid", "weight", "urban", "welfare"]]
                .rename(columns={"welfare": "hh_welfare"}),
                on="hhid", how="inner")   # inner: drop persons whose hh was dropped
    # (the hh ingest drops hh with weight<=0 / size 0 / welfare<0; persons in those
    #  hh have no anchored household -> excluded here too, keeping aggregates aligned)

    # ---- EXACT: no survey mother-id in either CILSS or EHCVM -> -1 everywhere
    r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical to Egypt)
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

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]) \
        .reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_civ_{year}.parquet")

    # ----- VERIFY household aggregates vs frozen hh parquet (step 2) -----
    rg = out.groupby("hhid").agg(n_kids_r=("is_child", "sum"),
                                 n_mem_r=("line", "size"),
                                 weight=("weight", "first")).reset_index()
    cmp = rg.merge(hh[["hhid", "weight", "n_kids", "n_members"]]
                   .rename(columns={"weight": "weight_hh"}), on="hhid", how="outer")
    pop_r = float((cmp.weight.fillna(0) * cmp.n_mem_r.fillna(0)).sum())
    pop_h = float((cmp.weight_hh.fillna(0) * cmp.n_members.fillna(0)).sum())
    kph_r = float(np.average(cmp.n_kids_r.fillna(0),
                             weights=cmp.weight.fillna(0)))
    kph_h = float(np.average(cmp.n_kids.fillna(0),
                             weights=cmp.weight_hh.fillna(0)))
    both = cmp.dropna(subset=["n_kids_r", "n_kids"])
    kid_mismatch = int((both.n_kids_r != both.n_kids).sum())
    mem_mismatch = int((both.n_mem_r != both.n_members).sum())
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    src = "CILSS" if year in CILSS else "EHCVM"
    print(f"{year} [{src}]: {len(out):>7,} persons, {len(rg):>6,} hh | "
          f"PROB-linked {pr/max(nk,1)*100:4.1f}% | female={out.female.mean():.2f}")
    print(f"      kids/hh roster {kph_r:.4f} vs hh {kph_h:.4f} "
          f"(d {abs(kph_r-kph_h)/max(kph_h,1e-9)*100:.2f}%) | "
          f"pop roster {pop_r/1e6:.4f}M vs hh {pop_h/1e6:.4f}M "
          f"(d {abs(pop_r-pop_h)/max(pop_h,1e-9)*100:.2f}%)")
    print(f"      per-hh n_kids mismatches {kid_mismatch}/{len(both)} | "
          f"n_members mismatches {mem_mismatch}/{len(both)} | "
          f"hh only-in-roster {int(cmp.n_members.isna().sum())} "
          f"only-in-hh {int(cmp.n_kids_r.isna().sum())}")


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or WAVES
    for y in only:
        build(y)
    print("done -> data/clean/roster_civ_*.parquet")


if __name__ == "__main__":
    main()
