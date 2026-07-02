"""01m_roster_ind.py — person-level roster + mother assignment for India.

Emits data/clean/roster_ind_{year}.parquet (one row per person) for every wave in
runner.COUNTRIES['ind']['waves'] = [1987, 1993, 2004, 2011, 2022]. hh_*.parquet is
NOT touched (the frozen base-7 household files and HH results stay valid).

Per-household fields (weight, urban, hh_welfare, and — for downstream checks — the
frozen n_adults/n_members/n_kids) are merged in FROM data/clean/hh_ind_{year}.parquet
so the roster's HOUSEHOLD AGGREGATES MATCH the frozen pipeline by construction. The
person rows (age, sex, relation, line) come from the raw NSS/HCES person blocks read
EXACTLY as 01_ingest_ind.py reads them (same files, same hhid keys, same dedup).

Mother assignment, two ways:
  - EXACT : India has NO survey mother line-number in ANY wave's digitized data, so
            exact_mother = -1 for every person, every wave (the EXACT chain is
            therefore infeasible and 02b will run HH + PROB only).
  - PROB  : the SAME mother-id-blind heuristic as Egypt. For each child (age<=17):
            among co-resident women aged 15-64 with (woman_age - child_age) in
            [14,45], pick the head's spouse / female head first, else the woman whose
            age gap is closest to 27; tie -> lowest line. No eligible woman ->
            UNRESOLVED (-1, held fixed downstream).
            PROB needs person SEX (to find women). Now available in ALL FIVE
            India waves, so prob_mother is populated for every wave.

Variable decoding (verified by value distribution; codes confirmed against the
n(head) == n(households) and ~51% male identities before use):
  NSS 43/50 person block (block_4_person_records), integer codes:
      relate = B4_q3 (1=head, 2=spouse, 5=unmarried child, ...; standard NSS codes;
               n(relate==1) ~= n households)
      sex    = B4_q4 (1=male, 2=female; male count > female -> India sex ratio)
      age    = B4_q5 (0-99)
  NSS 61 (2004) person block (CSV export), STRING LABELS (not codes -- the same
  text-label export as Sector; _num() had blanked them, the 0%-linkage bug):
      relate = B4_q3 ("Self"->head, "Spouse of head"->spouse, "Unmarried child",
               ...; n("Self") == 124,644 == n households)
      sex    = B4_q4 ("Male"/"Female"; 51.3% male)
      age    = B4_q5
  NSS 68 (2011) person block (Block 4 via d11_nss68_fix.py, integer codes):
      relate = Relation ("Relation to head(code)"; 1=head, 2=spouse, ...;
               n(==1) == 101,662 == n households)
      sex    = Sex (1=male, 2=female; 51.4% male)
      age    = Age
  HCES 2022-23 person block (level_02_section_3):
      person serial = b3q1, relate = b3q3, sex = b3q4 (1=M,2=F,3=other),
      age = b3q5 (0-120)

Columns: hhid, line, age, female (1/0), relate, weight, urban (0/1), hh_welfare,
is_child (age<=17), is_child14 (age<=14), exact_mother (-1), prob_mother (line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ind"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap

# Waves from the runner: every entry in COUNTRIES['ind']['waves']. 2023 (HCES
# 2023-24) is deliberately NOT in the chain (no PIP anchor) so no roster is built
# for it, matching the household pipeline.
WAVES = [1987, 1993, 2004, 2011, 2022]
HH_ONLY = set()   # all waves now carry person sex + relation -> PROB everywhere


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------- person rosters
# Each loader returns a person-level frame with: hhid(str), line(int),
# age(float), female(0/1 or NaN), relate(int or NaN). Read EXACTLY as
# 01_ingest_ind.py reads the corresponding wave (same files, hhid, dedup).
def _persons_nss4350(tag: str) -> pd.DataFrame:
    pp = pd.read_parquet(
        next((RAW / tag / "extracted").glob("block_4_person*.parquet")))
    pp = pp.drop_duplicates("Person_key")          # Nesstar export has exact dupes
    return pd.DataFrame({
        "hhid": pp.HHID.astype(str),
        "line": _num(pp["B4_q1"]),                  # within-hh person serial
        "age": _num(pp["B4_q5"]),
        "female": (_num(pp["B4_q4"]) == 2).astype("float"),   # 1=M, 2=F
        "relate": _num(pp["B4_q3"]),               # 1=head, 2=spouse, ...
    })


def _persons_nss61() -> pd.DataFrame:
    # The CSV export carries the person block. B4_q3 (relation) and B4_q4 (sex)
    # arrive as the STRING LABELS, not the integer codes (same as Sector in the
    # CES ingest), so _num() blanked them -- the cause of the 0% linkage. Read
    # them as text: B4_q4 in {"Male","Female"}; B4_q3 in {"Self","Spouse of
    # head","Unmarried child","Married child","Grandchild",...}. Verified
    # n("Self") == 124,644 == n households; sex 51.3% male.
    csv = (RAW / "nss61" / "data_csv" /
           "Household Consumer Expenditure, July 2004 - June 2005_Csv" /
           "Block 4_Person records.csv")
    pp = pd.read_csv(csv, low_memory=False, encoding="latin-1")
    pp = pp.drop_duplicates("Person_key")
    rel = pp["B4_q3"].astype(str).str.strip().str.lower()
    # only head/spouse matter to the PROB preference -> map to NSS codes 1/2;
    # all other relations to 99 (never preferred, never a mother by id)
    relate = np.select(
        [rel.eq("self"), rel.eq("spouse of head")],
        [1, 2], default=99).astype(float)
    return pd.DataFrame({
        "hhid": pp.HHID.astype(str).str.strip(),
        "line": _num(pp["B4_q1"]),
        "age": _num(pp["B4_q5"]),
        "female": pp["B4_q4"].astype(str).str.strip().str.lower()
                    .eq("female").astype("float"),
        "relate": relate,
    })


def _persons_nss68() -> pd.DataFrame:
    # extracted_fixed person.parquet now carries Relation + Sex (Block 4
    # "Relation to head(code)" and "Sex"; added to d11_nss68_fix.py BLOCKS and
    # re-extracted). Standard NSS codes: Relation 1=head, 2=spouse, 3=married
    # child, 4=spouse of married child, 5=unmarried child, ...; Sex 1=male,
    # 2=female. Verified n(Relation==1) == 101,662 == n households; sex 51.4%
    # male.
    pp = pd.read_parquet(RAW / "nss68" / "extracted_fixed" / "person.parquet")
    pp = pp.drop_duplicates(["HHID", "Person_sr_no"])
    return pd.DataFrame({
        "hhid": pp.HHID.astype(str),
        "line": _num(pp["Person_sr_no"]),
        "age": _num(pp["Age"]),
        "female": (_num(pp["Sex"]) == 2).astype("float"),   # 1=male, 2=female
        "relate": _num(pp["Relation"]),                     # 1=head, 2=spouse
    })


def _persons_hces2022() -> pd.DataFrame:
    H22 = RAW / "hces2022" / "extracted"
    H22KEYS = ["fsu", "b1q1pt10", "b1q1pt11", "b1q1pt12"]
    l02 = pd.read_parquet(H22 / "level_02_section_3.parquet")
    hhid = l02[H22KEYS[0]].astype(str).str.strip().str.cat(
        [l02[k].astype(str).str.strip() for k in H22KEYS[1:]], sep="_")
    pp = l02.assign(_hhid=hhid).drop_duplicates(["_hhid", "b3q1"])
    return pd.DataFrame({
        "hhid": pp._hhid,
        "line": _num(pp["b3q1"]),
        "age": _num(pp["b3q5"]),
        "female": (_num(pp["b3q4"]) == 2).astype("float"),   # 1=M,2=F,3=other
        "relate": _num(pp["b3q3"]),
    })


PERSONS = {
    1987: lambda: _persons_nss4350("nss43"),
    1993: lambda: _persons_nss4350("nss50"),
    2004: _persons_nss61,
    2011: _persons_nss68,
    2022: _persons_hces2022,
}


def build(year: int) -> None:
    hhp = pd.read_parquet(CLEAN / f"hh_ind_{year}.parquet")
    hhp = hhp[["hhid", "weight", "urban", "welfare", "n_adults",
               "n_members", "n_kids"]].copy()
    hhp["hhid"] = hhp.hhid.astype(str)

    p = PERSONS[year]()
    # keep only persons whose household survives in the frozen parquet, so the
    # roster's per-hh aggregates are taken on EXACTLY the frozen household set
    p = p.merge(hhp.rename(columns={"welfare": "hh_welfare"}),
                on="hhid", how="inner")
    p["urban"] = p.urban.astype(int)
    # line: fall back to a stable within-hh sequence if a serial is missing
    p["line"] = p.line.fillna(0)
    if (p.line <= 0).any():
        p["line"] = p.groupby("hhid").cumcount() + 1
    p["line"] = p.line.astype(int)

    p["is_child"] = (p.age <= 17).astype(int)
    p["is_child14"] = (p.age <= 14).astype(int)

    # ---- EXACT: India has no survey mother line-number in any wave -> -1
    p["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (needs person sex). A wave with no
    # sex at all would fall back to prob_mother = -1; all India waves now have it.
    if year in HH_ONLY or p.female.isna().all():
        p["prob_mother"] = -1
    else:
        p["female"] = p.female.fillna(0)
        kids = p[p.is_child == 1][["hhid", "line", "age"]].rename(
            columns={"line": "clin", "age": "cage"})
        women = p[(p.female == 1) & (p.age.between(15, 64))][
            ["hhid", "line", "age", "relate"]].rename(
            columns={"line": "wlin", "age": "wage"})
        women["pref"] = women.relate.isin([1, 2]).astype(int)  # head/spouse first
        j = kids.merge(women, on="hhid", how="inner")
        gap = j.wage - j.cage
        j = j[(gap >= GAP_LO) & (gap <= GAP_HI)].copy()
        j["score"] = j.pref * 1000 - (j.wage - j.cage - GAP_IDEAL).abs()
        j = j.sort_values(["hhid", "clin", "score", "wlin"],
                          ascending=[True, True, False, True])
        pick = j.groupby(["hhid", "clin"], as_index=False).first()[
            ["hhid", "clin", "wlin"]]
        p = p.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                    on=["hhid", "line"], how="left")
        p["prob_mother"] = np.where(p.is_child.eq(1),
                                    p.prob_mother.fillna(-1), -1).astype(int)

    p["female"] = p.female.fillna(0).astype(int) if not (year in HH_ONLY) else 0
    p["relate"] = p.relate.fillna(-1).astype(int)
    p["exact_mother"] = p.exact_mother.astype(int)

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother",
            "prob_mother"]
    out = p[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]) \
                 .reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_ind_{year}.parquet")

    # ---------------- validation vs frozen hh_ind_{year}.parquet ----------------
    hhu = out.groupby("hhid").agg(weight=("weight", "first"),
                                  n_kids=("is_child", "sum"),
                                  n_roster=("line", "size")).reset_index()
    # weighted population from roster = sum over persons of their hh weight
    # (one row per person), i.e. sum_hh weight * roster_size
    rost_pop = float(out.weight.sum()) / 1e6
    # weighted children-per-hh from the roster's per-hh kid counts
    rost_kph = np.average(hhu.n_kids, weights=hhu.weight)
    # frozen reference
    frz = pd.read_parquet(CLEAN / f"hh_ind_{year}.parquet")
    frz_pop = float((frz.weight * frz.n_members).sum()) / 1e6
    frz_kph = np.average(frz.n_kids, weights=frz.weight)
    dpop = abs(rost_pop - frz_pop) / frz_pop * 100
    dkph = abs(rost_kph - frz_kph) / frz_kph * 100

    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag = "HH-ONLY" if year in HH_ONLY else "PROB"
    print(f"{year} [{flag}]: {len(out):>8,} persons | hh {len(hhu):>7,} | "
          f"children {nk:>7,} | PROB-linked "
          f"{(pr/nk*100 if nk else 0):4.1f}% | female={out.female.mean():.2f}")
    print(f"      pop roster {rost_pop:7.1f}M vs frozen {frz_pop:7.1f}M "
          f"(d={dpop:.2f}%) | kids/hh roster {rost_kph:.4f} vs frozen "
          f"{frz_kph:.4f} (d={dkph:.2f}%)"
          + ("  *** >1% MISMATCH ***" if max(dpop, dkph) > 1.0 else "  OK"))


if __name__ == "__main__":
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or WAVES
    for y in only:
        build(y)
    print("done -> data/clean/roster_ind_*.parquet")
