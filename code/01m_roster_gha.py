"""01m_roster_gha.py — person-level roster + mother assignment for Ghana (GLSS).

Emits data/clean/roster_gha_{year}.parquet (one row per person). hh_*.parquet is
NOT touched (the frozen household tables + results stay valid). The roster's
HOUSEHOLD AGGREGATES (weighted pop, kids-per-hh) reproduce hh_gha_{year}.parquet
because welfare / weight / urban / kid-counts are read EXACTLY as 01_ingest_gha.py
reads them (welfare = real per-capita welfare x hhsize; age<=17 child count over the
full roster with the same <=120 guard; identical hhid keys).

Mother assignment, two ways (mirrors 01m_roster_egy.py):
  - EXACT : child -> survey mother line-number (GLSS `s1q19`, kept only when the
            mother is flagged co-resident `s1q18==1` and s1q19 resolves to a
            co-resident person's line `pid`). 2005 & 2016 only; ~99-100% of kids
            with a mother-id link. 1991 SHIP roster has NO mother variable ->
            exact_mother=-1 for all (FLAG: EXACT chain not feasible).
  - PROB  : a deterministic heuristic that is BLIND to s1q19 (simulates a survey
            lacking a mother id), so EXACT vs PROB is an honest validation. For each
            child (age<=17): among co-resident women aged 15-64 with
            (woman_age - child_age) in [14,45], pick the head's spouse / female head
            first, else the woman whose age gap is closest to 27; tie -> lowest line.
            No eligible woman -> UNRESOLVED (held fixed, not silently assigned).

Per-wave variable map (probed + label-verified against each .dta):
  1991 GHA_1991_I.dta : key HID('3002/11'), line INDID, age AGEY, SEX 0=Female/1=Male,
                        RELAT 1=Head/2=Spouse; NO mother var. HH aggregate GHA_1991_H.dta
                        (WTA_HH, PCEXPDR x HHSIZE, RURURB 2=urban).
  2005 sec1.dta       : key clust_nh, line pid, age s1q5y, s1q2 1=male/2=female,
                        s1q3 1=head/2=spouse, s1q18 mother-in-hh(1=yes), s1q19 mother id.
                        HH aggregate pov_gh5.dta (weight, welfare x hhsize, loc2 1=urban).
  2016 g7sec1.dta     : key hid('70001/01'), line pid, age s1q5y, s1q2 1=male/2=female,
                        s1q3 1=head/2=spouse, s1q18 mother-in-hh(1=yes), s1q19 mother id.
                        (value labels stripped in this file -> codes verified by value
                        distribution: s1q3==1 count == #households; s1q2==2 == female.)
                        HH aggregate 18_GHA_POV_2017_GLSS7.dta (WTA_S, welfare x hhsize,
                        rururb 1=urban).

CAUTION: GHA welfare is equivalence-SCALED in PIP's source (real regionally-adjusted
per-capita expenditure). We reuse the ingest's construction verbatim so household
welfare matches hh_gha_*.parquet to the byte; the transport reads hh_*.parquet anyway.

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare, is_child(<=17),
is_child14(<=14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "gha"
OUT = ROOT / "data" / "clean"
G7 = RAW / "glss2017" / "GLSS7stata" / "g7stata" / "extracted"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- #
# Per-wave loaders: return (roster_df, hh_df). roster_df columns are
# standardized to hhid, line, age, female, relate. hh_df has
# hhid (index), weight, urban, hh_welfare.  All construction mirrors
# 01_ingest_gha.py exactly so household aggregates match hh_gha_{year}.parquet.
# --------------------------------------------------------------------------- #
def load_1991():
    ship = RAW / "glss1991_ship"
    r = pd.read_stata(ship / "GHA_1991_I.dta", convert_categoricals=False,
                      columns=["HID", "INDID", "AGEY", "SEX", "RELAT"])
    roster = pd.DataFrame({
        "hhid": r.HID.astype(str).str.strip(),
        "line": _num(r.INDID),
        "age": _num(r.AGEY),
        "female": (_num(r.SEX) == 0).astype(int),   # SEX 0=Female, 1=Male
        "relate": _num(r.RELAT),                     # 1=Head, 2=Spouse
        "mother_id": np.nan,                         # no mother var in SHIP roster
        "mother_pres": 0,
    })
    p = pd.read_stata(ship / "GHA_1991_H.dta", convert_categoricals=False,
                      columns=["HID", "HHSIZE", "WTA_HH", "PCEXPDR", "RURURB"])
    hh = pd.DataFrame({
        "hhid": p.HID.astype(str).str.strip(),
        "weight": _num(p.WTA_HH).to_numpy(),
        "urban": (_num(p.RURURB) == 2).astype(int).to_numpy(),
        "hh_welfare": (_num(p.PCEXPDR) * _num(p.HHSIZE)).to_numpy(),
    }).set_index("hhid")
    return roster, hh, False   # has_mother=False


def load_2005():
    base = RAW / "glss2005" / "GLSS5-Data" / "stata"
    r = pd.read_stata(base / "parta" / "sec1.dta", convert_categoricals=False,
                      columns=["clust", "nh", "pid", "s1q2", "s1q3", "s1q5y",
                               "s1q18", "s1q19"])
    key = r.clust.astype("Int64").astype(str) + "_" + r.nh.astype("Int64").astype(str)
    roster = pd.DataFrame({
        "hhid": key,
        "line": _num(r.pid),
        "age": _num(r["s1q5y"]),
        "female": (_num(r["s1q2"]) == 2).astype(int),   # 1=male, 2=female
        "relate": _num(r["s1q3"]),                       # 1=head, 2=spouse
        "mother_id": _num(r["s1q19"]),
        "mother_pres": (_num(r["s1q18"]) == 1).astype(int),  # mother lives in hh
    })
    p = pd.read_stata(base / "aggregates" / "pov_gh5.dta", convert_categoricals=False,
                      columns=["clust", "nh", "hhsize", "weight", "welfare", "loc2"])
    hh = pd.DataFrame({
        "hhid": p.clust.astype("Int64").astype(str) + "_" + p.nh.astype("Int64").astype(str),
        "weight": _num(p.weight).to_numpy(),
        "urban": (_num(p.loc2) == 1).astype(int).to_numpy(),    # 1=urban
        "hh_welfare": (_num(p.welfare) * _num(p.hhsize)).to_numpy(),
    }).set_index("hhid")
    return roster, hh, True


def load_2016():
    r = pd.read_stata(G7 / "g7sec1.dta", convert_categoricals=False,
                      columns=["hid", "pid", "s1q2", "s1q3", "s1q5y", "s1q18", "s1q19"])
    roster = pd.DataFrame({
        "hhid": r.hid.astype(str).str.strip(),
        "line": _num(r.pid),
        "age": _num(r["s1q5y"]),
        "female": (_num(r["s1q2"]) == 2).astype(int),   # verified by distribution
        "relate": _num(r["s1q3"]),                       # 1=head, 2=spouse (by dist)
        "mother_id": _num(r["s1q19"]),
        "mother_pres": (_num(r["s1q18"]) == 1).astype(int),
    })
    p = pd.read_stata(G7 / "18_GHA_POV_2017_GLSS7.dta", convert_categoricals=False,
                      columns=["hid", "hhsize", "WTA_S", "welfare", "rururb"])
    hh = pd.DataFrame({
        "hhid": p.hid.astype(str).str.strip(),
        "weight": _num(p.WTA_S).to_numpy(),
        "urban": (_num(p.rururb) == 1).astype(int).to_numpy(),  # 1=urban
        "hh_welfare": (_num(p.welfare) * _num(p.hhsize)).to_numpy(),
    }).set_index("hhid")
    return roster, hh, True


LOADERS = {1991: load_1991, 2005: load_2005, 2016: load_2016}


def build(year):
    roster, hh, has_mother = LOADERS[year]()

    # age guard identical to ingest _kids: >120 -> NaN (so child counts match)
    roster["age"] = roster.age.where(roster.age <= 120, np.nan)
    roster["is_child"] = (roster.age <= 17).astype(int)
    roster["is_child14"] = (roster.age <= 14).astype(int)

    # attach household weight / urban / welfare (inner join == ingest's join)
    r = roster.merge(hh, left_on="hhid", right_index=True, how="inner")

    # ---- EXACT: survey mother-id, kept only if present-flag set + resolves to a
    #      co-resident line. (1991: no mother var -> all -1.)
    if has_mother:
        lineset = r.groupby("hhid")["line"].apply(set)

        def _resolves(row):
            s = lineset.get(row.hhid)
            return bool(s) and (row.mother_id in s)

        valid_exact = (r.mother_pres == 1) & r.mother_id.notna() & (r.mother_id > 0) \
            & r.apply(_resolves, axis=1)
        r["exact_mother"] = np.where(r.is_child.eq(1) & valid_exact,
                                     r.mother_id, -1).astype(int)
    else:
        r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical rule to Egypt)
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
    out.to_parquet(OUT / f"roster_gha_{year}.parquet")

    # ---------- VERIFY against hh_gha_{year}.parquet ----------
    hhp = pd.read_parquet(OUT / f"hh_gha_{year}.parquet")
    # roster-derived household aggregates
    agg = out.groupby("hhid").agg(weight=("weight", "first"),
                                  n_kids=("is_child", "sum"),
                                  n_members=("line", "size")).reset_index()
    # weighted pop & kids/hh from roster vs hh table
    pw_r = agg.weight * agg.n_members
    kph_r = np.average(agg.n_kids, weights=agg.weight)
    pw_h = hhp.weight * hhp.n_members
    kph_h = np.average(hhp.n_kids, weights=hhp.weight)
    pop_err = pw_r.sum() / pw_h.sum() - 1
    kph_err = kph_r / kph_h - 1
    # per-hh exactness (same key space)
    m = agg.set_index("hhid").join(hhp.set_index("hhid")[["n_kids"]], how="inner",
                                   rsuffix="_hh")
    kids_exact = float((m.n_kids == m.n_kids_hh).mean())

    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    flag = "" if has_mother else "  [no mother var -> EXACT=-1 all]"
    print(f"{year}: {len(out):>7,} persons | children {nk:>6,} | "
          f"EXACT-linked {ex/nk*100:4.1f}% | PROB-linked {pr/nk*100:4.1f}% | "
          f"female={out.female.mean():.2f}{flag}")
    print(f"      VERIFY pop {pw_r.sum()/1e6:6.3f}M vs hh {pw_h.sum()/1e6:6.3f}M "
          f"({pop_err*100:+.2f}%) | kids/hh {kph_r:.3f} vs {kph_h:.3f} "
          f"({kph_err*100:+.2f}%) | per-hh n_kids exact {kids_exact*100:.1f}%")
    if abs(pop_err) > 0.01 or abs(kph_err) > 0.01:
        print("      *** WARNING: aggregate mismatch > 1% ***")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for y in (1991, 2005, 2016):
        build(y)
    print("done -> data/clean/roster_gha_*.parquet")
