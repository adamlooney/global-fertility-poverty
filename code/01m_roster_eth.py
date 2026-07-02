"""01m_roster_eth.py — person-level roster + mother assignment for Ethiopia.

Emits data/clean/roster_eth_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household files / results stay valid). Household aggregates
(weighted population, kids-per-hh) reproduce data/clean/hh_eth_{year}.parquet to
within ~1% by reusing EXACTLY how 01_ingest_eth.py reads each wave (file paths,
roster key, age column, member filter, welfare, weight, urban, child = age<=17).

Waves (runner.COUNTRIES['eth']['waves']):
  1999, 2004 -> SHIP/HICES ETH_{2000,2004}_I_P.dta roster (no mother id) +
                ETH_*_H_P.dta (PCEXP x HHSIZE welfare, WTA_HH, RURURB[1=rural,
                2=urban]). SHIP SEX is 0=Female / 1=Male (NOT the usual coding).
                No survey mother id -> exact_mother = -1 for all (EXACT chain is
                therefore infeasible for ETH; PROB runs on every wave).
  2015       -> ESS3 sect1_hh_w3.dta (key household_id2; line hh_s1q00; relate
                hh_s1q02 [1=head 2=spouse]; sex hh_s1q03 [1=M 2=F]; age hh_s1q04a;
                EXACT mother hh_s1q17 [mother's roster id]; member hh_s1q04c).
  2021       -> ESS5 sect1_hh_w5.dta (key household_id; line individual_id; relate
                s1q01 [1=head 2=spouse]; sex s1q02 [1=M 2=F]; age s1q03a; EXACT
                mother s1q18 [mother's person id]; member s1q05).

Mother assignment, two ways:
  - EXACT : child -> survey mother line-number, kept only when it resolves to a
            co-resident person. SHIP has none -> -1.
  - PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py).
            Among co-resident women aged 15-64 with (woman_age - child_age) in
            [14,45], prefer the head's spouse / female head, else the woman whose
            gap is closest to 27; tie -> lowest line. No eligible woman -> -1.

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eth"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
#  Per-wave readers — return a person-level frame with the harmonized columns
#  hhid, line, age, female, relate, weight, urban, hh_welfare, plus a raw
#  EXACT mother line (-1 where the survey carries none). Welfare/weight/urban
#  are read EXACTLY as 01_ingest_eth.py does so HH aggregates match.
# --------------------------------------------------------------------------- #
def read_ship(year):
    """SHIP/HICES year is the file year (2000 for PIP-1999, 2004 for PIP-2004)."""
    d = RAW / f"ship{year}"
    ind = pd.read_stata(d / f"ETH_{year}_I_P.dta", convert_categoricals=False,
                        columns=["HID_P", "INDID", "SEX", "RELAT", "AGEY"])
    hh = pd.read_stata(d / f"ETH_{year}_H_P.dta", convert_categoricals=False,
                       columns=["HID_P", "PCEXP", "HHSIZE", "WTA_HH", "RURURB"])
    r = pd.DataFrame({
        "hhid": ind.HID_P.astype(str).str.strip(),
        "line": _num(ind.INDID),
        "age": _num(ind.AGEY).where(lambda a: a <= 120, np.nan),
        "female": (_num(ind.SEX) == 0).astype(int),   # SHIP: 0=Female, 1=Male
        "relate": _num(ind.RELAT)})
    base = pd.DataFrame({
        "hhid": hh.HID_P.astype(str).str.strip(),
        "weight": _num(hh.WTA_HH),
        "hh_welfare": _num(hh.PCEXP) * _num(hh.HHSIZE),
        "urban": (_num(hh.RURURB) == 2).astype(int)})
    r = r.merge(base, on="hhid", how="inner")
    r["exact_mother"] = -1            # SHIP carries no mother id
    return r


def read_ess(year, rfile, key, line_col, relate_col, sex_col, age_col,
             mother_col, member_col, cfile, wcol, urban_fn):
    roster = pd.read_stata(rfile, convert_categoricals=False)
    agg = pd.read_stata(cfile, convert_categoricals=False)
    # member filter, EXACTLY as 01_ingest_eth.py: keep ==1 (still a member) or NaN
    if member_col in roster.columns:
        mem = _num(roster[member_col])
        roster = roster[mem.isin([1]) | mem.isna()]
    r = pd.DataFrame({
        "hhid": roster[key].astype(str).str.strip(),
        "line": _num(roster[line_col]),
        "age": _num(roster[age_col]).where(lambda a: a <= 120, np.nan),
        "female": (_num(roster[sex_col]) == 2).astype(int),   # ESS: 1=M, 2=F
        "relate": _num(roster[relate_col]),
        "_mother": _num(roster[mother_col])})
    base = pd.DataFrame({
        "hhid": agg[key].astype(str).str.strip(),
        "weight": _num(agg[wcol]),
        "hh_welfare": _num(agg.total_cons_ann),
        "urban": urban_fn(agg).astype(int)})
    # inner-join to the consumption aggregate -> same household set as the hh table
    r = r.merge(base, on="hhid", how="inner")
    r["exact_mother"] = r._mother
    return r.drop(columns="_mother")


READERS = {
    1999: lambda: read_ship(2000),
    2004: lambda: read_ship(2004),
    2015: lambda: read_ess(
        2015, RAW / "ess2015" / "Household" / "sect1_hh_w3.dta",
        "household_id2", "hh_s1q00", "hh_s1q02", "hh_s1q03", "hh_s1q04a",
        "hh_s1q17", "hh_s1q04c", RAW / "ess2015" / "cons_agg_w3.dta",
        "pw_w3", lambda a: _num(a.rural).isin([2, 3])),
    2021: lambda: read_ess(
        2021, RAW / "ess2021" / "sect1_hh_w5.dta",
        "household_id", "individual_id", "s1q01", "s1q02", "s1q03a",
        "s1q18", "s1q05", RAW / "ess2021" / "cons_agg_w5.dta",
        "pw_w5", lambda a: _num(a.saq14) == 2),
}


def assign_mothers(r):
    r = r.copy()
    r["is_child"] = (r.age <= 17).astype(int)        # NaN age -> 0 (member, not kid)
    r["is_child14"] = (r.age <= 14).astype(int)

    # ---- EXACT: survey mother line, kept only if it resolves to a co-resident
    pnset = r.groupby("hhid")["line"].apply(set)

    def _resolves(row):
        s = pnset.get(row.hhid)
        return bool(s) and (row._em in s)
    r["_em"] = r.exact_mother
    valid = r.is_child.eq(1) & r._em.notna() & (r._em > 0) \
        & r.apply(_resolves, axis=1)
    r["exact_mother"] = np.where(valid, r._em, -1).astype(int)
    r = r.drop(columns="_em")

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
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[
        ["hhid", "clin", "wlin"]]
    r = r.merge(pick.rename(columns={"clin": "line", "wlin": "prob_mother"}),
                on=["hhid", "line"], how="left")
    r["prob_mother"] = np.where(r.is_child.eq(1),
                                r.prob_mother.fillna(-1), -1).astype(int)
    return r


def verify(year, out):
    """Compare roster household aggregates with the frozen hh_eth_{year}.parquet."""
    hh = pd.read_parquet(CLEAN / f"hh_eth_{year}.parquet")
    hh["hhid"] = hh.hhid.astype(str)
    # restrict roster to the household set the hh table actually kept
    keep = out[out.hhid.isin(set(hh.hhid))]
    rg = keep.groupby("hhid").agg(weight=("weight", "first"),
                                  n_members=("line", "size"),
                                  n_kids=("is_child", "sum")).reset_index()
    rg = rg.merge(hh[["hhid", "weight", "n_members", "n_kids"]],
                  on="hhid", suffixes=("_r", "_h"))
    pw_r = (rg.weight_r * rg.n_members_r).sum()
    pw_h = (rg.weight_h * rg.n_members_h).sum()
    kph_r = np.average(rg.n_kids_r, weights=rg.weight_r)
    kph_h = np.average(rg.n_kids_h, weights=rg.weight_h)
    pop_d = abs(pw_r / pw_h - 1) * 100
    kph_d = abs(kph_r / kph_h - 1) * 100
    memmatch = (rg.n_members_r == rg.n_members_h).mean()
    kidmatch = (rg.n_kids_r == rg.n_kids_h).mean()
    ok = (pop_d < 1.0) and (kph_d < 1.0)
    print(f"  [verify {year}] pop roster {pw_r/1e6:.2f}M vs hh {pw_h/1e6:.2f}M "
          f"(d{pop_d:.2f}%) | kids/hh {kph_r:.3f} vs {kph_h:.3f} (d{kph_d:.2f}%) "
          f"| per-hh members match {memmatch:.3f}, kids match {kidmatch:.3f} "
          f"-> {'OK' if ok else 'MISMATCH'}")
    return ok


def build(year):
    r = READERS[year]()
    r = assign_mothers(r)
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    # match the hh-table household filter (weight>0, welfare>=0)
    keep_hh = out.groupby("hhid").agg(weight=("weight", "first"),
                                      hh_welfare=("hh_welfare", "first"))
    bad = keep_hh[(keep_hh.weight <= 0) | (keep_hh.hh_welfare < 0)].index
    out = out[~out.hhid.isin(set(bad))].reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_eth_{year}.parquet")

    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    exs = f"{ex/nk*100:4.1f}%" if nk else "  n/a"
    prs = f"{pr/nk*100:4.1f}%" if nk else "  n/a"
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT-linked {exs} | PROB-linked {prs} | female={out.female.mean():.2f}")
    verify(year, out)


def main():
    import importlib.util as ilu
    spec = ilu.spec_from_file_location("runner", str(ROOT / "code" / "03_run_phase1.py"))
    RUN = ilu.module_from_spec(spec); spec.loader.exec_module(RUN)
    waves = list(RUN.COUNTRIES["eth"]["waves"])
    only = [int(a) for a in sys.argv[1:]] or waves
    for y in only:
        build(y)
    print("done -> data/clean/roster_eth_*.parquet")


if __name__ == "__main__":
    main()
