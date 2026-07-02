"""01m_roster_uga.py — person-level roster + mother assignment for Uganda (UNPS).

Emits data/clean/roster_uga_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household tables + results stay valid). The roster's
HOUSEHOLD AGGREGATES (weighted pop, kids-per-hh) reproduce hh_uga_{year}.parquet
because welfare / weight / urban / kid-counts are read EXACTLY as 01_ingest_uga.py
reads them: welfare = pov nrrexp30 (household nominal monthly expenditure);
weight from GSEC1 (wgt09 / wgt); urban from the pov file; the household universe
is the pov x GSEC1 inner 1:1 join; child counts come from the GSEC2 roster with the
SAME member filter (h2q7 residential status) and the SAME age<=120 guard.

Mother assignment, two ways (mirrors 01m_roster_egy.py / 01m_roster_gha.py):
  - EXACT : UNPS GSEC2 has NO mother line-number variable in either wave -> there is
            no survey mother id to resolve, so exact_mother = -1 for ALL persons in
            BOTH waves (FLAG: EXACT chain not feasible for uga).
  - PROB  : a deterministic heuristic that is BLIND to any mother id (identical rule
            to Egypt/Ghana). For each child (age<=17): among co-resident women aged
            15-64 with (woman_age - child_age) in [14,45], pick the head's spouse /
            female head first, else the woman whose age gap is closest to 27;
            tie -> lowest line. No eligible woman -> UNRESOLVED (held fixed, not
            silently assigned).

Per-wave variable map (probed + label-verified against each .dta, 2026-06-28):
  GSEC2 roster vars are the same names both waves but watch the SEX coding:
    line = h2q? -> there is no person-line var in GSEC2; we synthesize `line` as the
           within-household sequence (1..n in file order) so prob_mother references a
           stable per-person id. (UNPS GSEC2 person order is the roster order.)
    relate = h2q4 : 1=Head, 2=Spouse, 3=Son/daughter, ... (label-verified both waves).
    sex    = h2q3 : female = (h2q3 == 2). 2019's value-label set is correct
             (1=Male, 2=Female). 2009's ATTACHED value-label set is a MISMATCHED 0/1
             set ({0:Female,1:Male}) glued onto 1/2-coded data — but code 1 still
             renders as "Male" and code 2 is the larger (female-majority) group, so
             female=(h2q3==2) is correct in BOTH waves. (Confirmed by distribution:
             2009 code2=9608 > code1(Male)=9126; 2019 code2(Female)=8333.)
    age    = h2q8.
    member filter = h2q7 (residential status): 2009 keep {1,2}; 2019 keep {1,2}+NaN
             (matches 01_ingest_uga.py exactly; aligns with hsize "usual members").

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare, is_child(<=17),
is_child14(<=14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uga"
OUT = ROOT / "data" / "clean"
U19 = RAW / "unps2019" / "UGA_2019_UNPS_v03_M_STATA14"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _key(s: pd.Series) -> pd.Series:
    """Normalize hhid identically to 01_ingest_uga.py._key."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("Int64").astype(str)
    return s.astype(str).str.strip()


# --------------------------------------------------------------------------- #
# Per-wave loaders: return (roster_df, hh_df).
#   roster_df: hhid, line, age, female, relate  (one row/person, member-filtered)
#   hh_df    : hhid (index), weight, urban, hh_welfare  (pov x gsec1 universe)
# All construction mirrors 01_ingest_uga.py so household aggregates match
# hh_uga_{year}.parquet.
# --------------------------------------------------------------------------- #
def load_2009():
    pov = pd.read_stata(RAW / "unps2005" / "2009" / "pov2009_10.dta",
                        convert_categoricals=False,
                        columns=["hhid", "urban", "hsize_m", "nrrexp30"])
    g1 = pd.read_stata(RAW / "unps2005" / "2009" / "2009_GSEC1.dta",
                       convert_categoricals=False, columns=["HHID", "wgt09"])
    r = pd.read_stata(RAW / "unps2005" / "2009" / "2009_GSEC2.dta",
                      convert_categoricals=False,
                      columns=["HHID", "h2q8", "h2q7", "h2q3", "h2q4"])
    # member filter identical to ingest: residential status 1/2 (usual member)
    r = r[_num(r.h2q7).isin([1, 2])].copy()
    roster = pd.DataFrame({
        "hhid": _key(r.HHID),
        "age": _num(r.h2q8),
        "female": (_num(r.h2q3) == 2).astype(int),   # 1=Male, 2=Female (see header)
        "relate": _num(r.h2q4),                       # 1=Head, 2=Spouse, ...
    })
    # pov x gsec1 inner universe (== ingest base) for weight/urban/welfare
    base = (pov.assign(hhid=_key(pov.hhid))
            .merge(g1.assign(hhid=_key(g1.HHID)), on="hhid", how="inner",
                   validate="1:1"))
    hh = pd.DataFrame({
        "hhid": base.hhid.to_numpy(),
        "weight": _num(base.wgt09).to_numpy(),
        "urban": (_num(base.urban) == 1).astype(int).to_numpy(),
        "hh_welfare": _num(base.nrrexp30).to_numpy(),
    }).set_index("hhid")
    return roster, hh


def load_2019():
    pov = pd.read_stata(U19 / "pov2019_20.dta", convert_categoricals=False,
                        columns=["hhid", "urban", "hsize", "nrrexp30"])
    g1 = pd.read_stata(U19 / "HH" / "gsec1.dta", convert_categoricals=False,
                       columns=["hhid", "wgt"])
    r = pd.read_stata(U19 / "HH" / "gsec2.dta", convert_categoricals=False,
                      columns=["hhid", "h2q8", "h2q7", "h2q3", "h2q4"])
    # member filter identical to ingest: keep {1,2} + NaN
    r = r[_num(r.h2q7).isin([1, 2]) | r.h2q7.isna()].copy()
    roster = pd.DataFrame({
        "hhid": _key(r.hhid),
        "age": _num(r.h2q8),
        "female": (_num(r.h2q3) == 2).astype(int),   # 1=Male, 2=Female (label-checked)
        "relate": _num(r.h2q4),                       # 1=Head, 2=Spouse, ...
    })
    base = (pov.assign(hhid=_key(pov.hhid))
            .merge(g1.assign(hhid=_key(g1.hhid)), on="hhid", how="inner",
                   validate="1:1"))
    hh = pd.DataFrame({
        "hhid": base.hhid.to_numpy(),
        "weight": _num(base.wgt).to_numpy(),
        "urban": (_num(base.urban) == 1).astype(int).to_numpy(),
        "hh_welfare": _num(base.nrrexp30).to_numpy(),
    }).set_index("hhid")
    return roster, hh


LOADERS = {2009: load_2009, 2019: load_2019}
HAS_MOTHER = {2009: False, 2019: False}   # UNPS GSEC2 has no mother-id either wave


def build(year):
    roster, hh = LOADERS[year]()
    has_mother = HAS_MOTHER[year]

    # synthesize a stable within-household person line (1..n in roster file order);
    # UNPS GSEC2 has no explicit person-number column.
    roster = roster.reset_index(drop=True)
    roster["line"] = roster.groupby("hhid").cumcount() + 1

    # age guard identical to ingest (_build: age <= 120 else NaN), then child flags
    roster["age"] = roster.age.where(roster.age <= 120, np.nan)
    roster["is_child"] = (roster.age <= 17).astype(int)
    roster["is_child14"] = (roster.age <= 14).astype(int)

    # restrict roster to the household universe in hh (== ingest base) via inner join
    r = roster.merge(hh, left_on="hhid", right_index=True, how="inner")

    # ---- EXACT: no mother-id in UNPS GSEC2 -> all -1
    r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical rule to Egypt/Ghana)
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
    out = (r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"])
           .reset_index(drop=True))
    out.to_parquet(OUT / f"roster_uga_{year}.parquet")

    # ---------- VERIFY against hh_uga_{year}.parquet ----------
    hhp = pd.read_parquet(OUT / f"hh_uga_{year}.parquet")
    agg = out.groupby("hhid").agg(weight=("weight", "first"),
                                  n_kids=("is_child", "sum"),
                                  n_members=("line", "size")).reset_index()
    # compare on the COMMON household key space (== how the transport will use it)
    m = agg.set_index("hhid").join(hhp.set_index("hhid")[["n_kids", "n_members",
                                                          "weight"]],
                                   how="inner", rsuffix="_hh")
    pw_r = m.weight * m.n_members
    pw_h = m.weight_hh * m.n_members_hh
    kph_r = np.average(m.n_kids, weights=m.weight)
    kph_h = np.average(m.n_kids_hh, weights=m.weight_hh)
    pop_err = pw_r.sum() / pw_h.sum() - 1
    kph_err = kph_r / kph_h - 1
    kids_exact = float((m.n_kids == m.n_kids_hh).mean())
    n_common = len(m)

    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag = "  [no mother var -> EXACT=-1 all]"
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT-linked  0.0% | PROB-linked {pr/nk*100:4.1f}% | "
          f"female={out.female.mean():.2f}{flag}")
    print(f"      VERIFY (n_common={n_common:,}/{len(hhp):,} hh) "
          f"pop {pw_r.sum()/1e6:6.3f}M vs hh {pw_h.sum()/1e6:6.3f}M "
          f"({pop_err*100:+.2f}%) | kids/hh {kph_r:.3f} vs {kph_h:.3f} "
          f"({kph_err*100:+.2f}%) | per-hh n_kids exact {kids_exact*100:.1f}%")
    if abs(pop_err) > 0.01 or abs(kph_err) > 0.01:
        print("      *** WARNING: aggregate mismatch > 1% ***")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    yrs = [int(a) for a in sys.argv[1:]] or [2009, 2019]
    for y in yrs:
        build(y)
    print("done -> data/clean/roster_uga_*.parquet")
