"""01m_roster_idn.py — person-level roster + mother assignment for Indonesia (IFLS).

Emits data/clean/roster_idn_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household files / results stay valid). Household aggregates
(weighted population, kids-per-hh) reproduce data/clean/hh_idn_{year}.parquet to
within ~1% by reusing EXACTLY how 01_ingest_idn.py reads each wave: the same roster
file, household key, age column, and member filter. Welfare / weight / urban are
pulled straight off the frozen hh table (welfare there is built from the KS modules,
which the roster does not carry), so they match by construction.

Waves (runner.COUNTRIES['idn']['waves'] = 1993, 1997, 2000, 2007, 2014):
  1993 -> bukkar2.dta. key=case, age=ar09yr, NO member filter (matches the ingest:
          1993 roster config has memcol=None). line=person ("HOUSEHOLD MEMBER
          NUMBER"); relate=ar02 (1=head 2=spouse 3=child); sex=ar07 (3=Female,
          1=Male — verified: 99.8% of spouses-of-head are code 3); EXACT
          mother=ar11 ("LINE NUMBER OF BIRTH MOTHER"), special codes 51/52/98/99
          mean mother not co-resident (only ar11 in 1..49 resolves to a line).
  1997 -> bk_ar1.dta. key=hhid97, age=age_97, member filter ar01a in {1,2,5}.
          line=pid97; relate=ar02; sex=ar07 (3=F); EXACT mother=ar11.
  2000 -> bk_ar1.dta. key=hhid00, age=ar09, member filter ar01a in {1,2,5}.
          line=pid00; relate=ar02; sex=ar07; EXACT mother=ar11.
  2007 -> bk_ar1.dta. key=hhid07, age=ar09, member filter ar01a in {1,2,5}.
          line=ar00 ("Person Identification"); relate=ar02; sex=ar07; mother=ar11.
  2014 -> bk_ar1.dta. key=hhid14, age=ar09, member filter ar01a in {1,2,5}.
          line=pid14; relate=ar02; sex=ar07; EXACT mother=ar11.

Mother assignment, two ways:
  - EXACT : child -> survey mother line-number (ar11), kept only when ar11 is a
            within-household line (1..49) that resolves to a co-resident person.
            Available on every IFLS wave.
  - PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py). Among
            co-resident women aged 15-64 with (woman_age - child_age) in [14,45],
            prefer the head's spouse / female head, else the woman whose gap is
            closest to 27; tie -> lowest line. No eligible woman -> -1.

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "idn"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap
MEMBER_CODES = {1, 2, 5}                  # IFLS current-member codes (== ingest)
MOTHER_LINE_MAX = 50                      # ar11 >=50 are not-resident/missing codes


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# Per-wave config mirrors 01_ingest_idn.py exactly (file, key, age, member col).
# memcol=None for 1993 -> NO member filter, matching the ingest's 1993 roster spec.
WAVES = {
    1993: {"dir": "ifls1993", "file": "bukkar2.dta", "key": "case",
           "age": "ar09yr", "line": "person", "memcol": None},
    1997: {"dir": "ifls1997", "file": "bk_ar1.dta", "key": "hhid97",
           "age": "age_97", "line": "pid97", "memcol": "ar01a"},
    2000: {"dir": "ifls2000", "file": "bk_ar1.dta", "key": "hhid00",
           "age": "ar09", "line": "pid00", "memcol": "ar01a"},
    2007: {"dir": "ifls2007", "file": "bk_ar1.dta", "key": "hhid07",
           "age": "ar09", "line": "ar00", "memcol": "ar01a"},
    2014: {"dir": "ifls2014", "file": "bk_ar1.dta", "key": "hhid14",
           "age": "ar09", "line": "pid14", "memcol": "ar01a"},
}


def read_roster(year, cfg):
    """Person frame with hhid/line/age/female/relate + raw EXACT mother line.

    Read EXACTLY as 01_ingest_idn.py reads the roster: same key, age column, and
    member filter (kept only where memcol is present), so n_members / n_kids
    rebuilt here reproduce the frozen hh table.
    """
    p = RAW / cfg["dir"] / cfg["file"]
    want = list(dict.fromkeys(
        [cfg["key"], cfg["line"], cfg["age"], "ar02", "ar07", "ar11"]
        + ([cfg["memcol"]] if cfg["memcol"] else [])))
    df = pd.read_stata(p, convert_categoricals=False, columns=want)

    df["_hh"] = df[cfg["key"]].astype(str).str.strip()
    if cfg["memcol"] and cfg["memcol"] in df.columns:   # 1997-2014 member filter
        kept = _num(df[cfg["memcol"]]).isin(MEMBER_CODES)
        print(f"  [{year}] roster member filter ({cfg['memcol']} in 1/2/5): "
              f"kept {kept.mean():.1%}")
        df = df[kept]

    age = _num(df[cfg["age"]])
    age = age.where(age <= 120, np.nan)                  # 999 etc. = missing
    r = pd.DataFrame({
        "hhid": df._hh.values,
        "line": _num(df[cfg["line"]]).values,
        "age": age.values,
        "female": (_num(df.ar07) == 3).astype(int).values,   # IFLS: 3=F, 1=M
        "relate": _num(df.ar02).values,
        "exact_mother": _num(df.ar11).values})              # raw; cleaned below
    return r


def attach_household(year, r):
    """Pull weight/urban/hh_welfare from the frozen hh table (welfare is built from
    the KS modules there) and restrict to that household set, so HH aggregates match
    by construction."""
    hh = pd.read_parquet(CLEAN / f"hh_idn_{year}.parquet",
                         columns=["hhid", "weight", "welfare", "urban"])
    hh["hhid"] = hh.hhid.astype(str)
    r = r.merge(hh.rename(columns={"welfare": "hh_welfare"}), on="hhid", how="inner")
    return r


def assign_mothers(r):
    r = r.copy()
    r["is_child"] = (r.age <= 17).astype(int)        # NaN age -> 0 (member, not kid)
    r["is_child14"] = (r.age <= 14).astype(int)

    # ---- EXACT: ar11 as a within-household line (1..49) resolving to a co-resident
    pnset = r.groupby("hhid")["line"].apply(lambda s: set(s.dropna().astype(int)))

    def _resolves(row):
        s = pnset.get(row.hhid)
        return bool(s) and (int(row._em) in s)
    r["_em"] = r.exact_mother
    valid = r.is_child.eq(1) & r._em.notna() & (r._em > 0) \
        & (r._em < MOTHER_LINE_MAX) & r.apply(_resolves, axis=1)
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
    """Compare roster household aggregates with the frozen hh_idn_{year}.parquet."""
    hh = pd.read_parquet(CLEAN / f"hh_idn_{year}.parquet")
    hh["hhid"] = hh.hhid.astype(str)
    rg = out.groupby("hhid").agg(weight=("weight", "first"),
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
    hh_cov = len(rg) / len(hh) * 100         # share of hh-table households covered
    ok = (pop_d < 1.0) and (kph_d < 1.0)
    print(f"  [verify {year}] pop roster {pw_r/1e3:.1f}k vs hh {pw_h/1e3:.1f}k "
          f"(d{pop_d:.2f}%) | kids/hh {kph_r:.3f} vs {kph_h:.3f} (d{kph_d:.2f}%) "
          f"| per-hh members match {memmatch:.3f}, kids match {kidmatch:.3f} "
          f"| hh coverage {hh_cov:.1f}% -> {'OK' if ok else 'MISMATCH'}")
    return ok


def build(year):
    cfg = WAVES[year]
    r = read_roster(year, cfg)
    r = attach_household(year, r)
    r = assign_mothers(r)
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_idn_{year}.parquet")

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
    spec = ilu.spec_from_file_location(
        "runner", str(ROOT / "code" / "03_run_phase1.py"))
    RUN = ilu.module_from_spec(spec); spec.loader.exec_module(RUN)
    waves = list(RUN.COUNTRIES["idn"]["waves"])
    only = [int(a) for a in sys.argv[1:]] or waves
    for y in only:
        build(y)
    print("done -> data/clean/roster_idn_*.parquet")


if __name__ == "__main__":
    main()
