"""01m_roster_ken.py — person-level roster + mother assignment for Kenya
(WMS 1992/1994/1997 + KIHBS 2005-06 / 2015-16).

Emits data/clean/roster_ken_{year}.parquet (one row per roster person). The frozen
hh_ken_{year}.parquet and the household-level results are NOT touched.

File paths / welfare / weight / urban / household key mirror code/01_ingest_ken.py
EXACTLY so the roster's household aggregates (weighted population, kids-per-hh)
reproduce hh_ken_{year}.parquet. The ingest counts kids from the SAME person files
this roster reads (no presence/absence filter), so the roster simply re-reads those
files and adds sex + relationship.

Mother assignment, two ways:
  - EXACT : Kenya has NO usable full mother line-number.
            * WMS 1992/1994/1997 and KIHBS 2005 carry no mother-id at all.
            * KIHBS 2015 has f02 ("Line number of the mother of the child") but ONLY
              for children aged <=5 (max age 5; ~27% of children) -> per the project
              decision it is IGNORED. So exact_mother = -1 for EVERY wave (the
              02b runner's exact_available() gate therefore (correctly) runs HH+PROB
              only).
  - PROB  : the SAME mother-id-blind heuristic used for Egypt. For each child
            (age<=17): among co-resident women aged 15-64 with (woman_age -
            child_age) in [14,45], pick the head / head's spouse first
            (relate in HEAD_SPOUSE[wave]), else the woman whose age gap is closest to
            27; tie -> lowest line. No eligible woman -> UNRESOLVED (-1, held fixed).

VARIABLE MEANINGS WERE VERIFIED against value labels / value distributions before use
(spouse-of-head is ~98% female in every usable wave; sex is balanced 1=Male/2=Female):
  1994 WEL1.SAV   : RELATION 1=Head 2=Spouse 3=Child ; SEX 1=M 2=F      (labels)
  1997 Fin-cor1   : relation 1=Head 3=Spouse 4=Child ; sex 1=M 2=F      (labels) ***
  2005 Section B  : b03 1=Head 2=Spouse 3=Son 4=Daughter ; b04 1=M 2=F  (distribution)
  2015 HH_Members : b03 1=Head 2=Spouse 3=Son/daughter ; b04 1=M 2=F    (labels)
  *** 1997 spouse code is 3, NOT 2 — parametrised per wave.

WMS-1992 CAVEAT (HH-only): rt192.dta is an old-Stata conversion whose person columns
are corrupted — `sex` is missing in whole-household blocks (~13% NaN, and where
present is implausibly imbalanced 77/23) and `relation` is incoherent (5-year-old
"spouses"). `age` survives (the ingest validates against it), so 1992 still supplies
correct kid-counts / population, but the PROB heuristic needs sex+relation, so it is
DISABLED for 1992: prob_mother = -1 for all and the wave is flagged HH-only.

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(<=17), is_child14(<=14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ken"
CLEAN = ROOT / "data" / "clean"
ISO = "ken"
WAVES = [1992, 1994, 1997, 2005, 2015]
HH_ONLY = {1992}                              # roster corrupted -> PROB disabled
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27        # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _key(cl, hh):
    return (_num(cl).astype("Int64").astype(str) + "_"
            + _num(hh).astype("Int64").astype(str))


# ---------------------------------------------------------------------------
# Per-wave person rosters. Each returns a DataFrame with:
#   hhid, line, age, female(1/0), relate(Int64), urban(1/0), weight, hh_welfare,
#   head_spouse_codes (set of relate codes meaning head OR head's spouse).
# Household welfare/weight/urban are assembled EXACTLY as in 01_ingest_ken.py and
# broadcast to persons by hhid.
# ---------------------------------------------------------------------------
def _broadcast_hh(r, hh):
    """hh: DataFrame indexed by hhid with columns weight, hh_welfare, urban."""
    return r.merge(hh, left_on="hhid", right_index=True, how="left")


def roster_1992():
    base = RAW / "wms1992" / "converted"
    # --- household welfare (identical to ingest_1992) -----------------------
    d = pd.read_stata(base / "rt292.dta", convert_categoricals=False)
    wkey = _key(d.cluster, d.hholdno)
    MON = ["maizemon", "cerealmo", "vegetmon", "meatmont", "dairymon",
           "sugarmon", "bevermon", "othermon", "oilsandf", "roots",
           "cookfuel", "utility", "nondurab", "salaries", "houseren",
           "transfer", "transpor", "recreati", "healthmo",
           "foodcro1", "cashcro1"]
    ANN = ["feesbasi", "uniforms", "books", "harambee", "feeshigh",
           "uniform2", "books2", "harambe1", "insuranc", "clothing",
           "healthye"]
    wel = (sum(_num(d[c]).clip(lower=0).fillna(0) for c in MON) * 12.0
           + sum(_num(d[c]).clip(lower=0).fillna(0) for c in ANN))
    welfare = wel.groupby(wkey).sum()

    # --- roster rt192 (age good; relation/sex CORRUPTED -> not used for PROB) -
    rr = pd.read_stata(base / "rt192.dta", convert_categoricals=False,
                       columns=["cluster", "hholdno", "serial", "relation",
                                "age", "sex", "wgt", "rururb"])
    hhid = _key(rr.cluster, rr.hholdno)
    # weight + rururb per hh = first (matches ingest's groupby.first)
    aux = pd.DataFrame({"_w": _num(rr.wgt).to_numpy(),
                        "_u": _num(rr.rururb).to_numpy()}, index=hhid)
    g = aux.groupby(level=0).first()
    # urban code chosen by higher pc-welfare median (replicates ingest_1992)
    members = pd.Series(1, index=hhid).groupby(level=0).sum()
    pcw = (welfare / members).reindex(g.index)
    meds = {int(v): pcw[(g._u == v).to_numpy()].median()
            for v in sorted(g._u.dropna().unique())}
    ucode = max(meds, key=meds.get)
    hh = pd.DataFrame({"weight": g._w,
                       "hh_welfare": welfare.reindex(g.index),
                       "urban": (g._u == ucode).astype(int)})
    r = pd.DataFrame({
        "hhid": hhid,
        "line": _num(rr.serial).astype("Int64"),
        "age": _num(rr.age).where(lambda a: a <= 120, np.nan),
        "female": np.nan,         # sex corrupted -> leave blank (HH-only wave)
        "relate": pd.array([pd.NA] * len(rr), dtype="Int64"),
    })
    r = _broadcast_hh(r, hh)
    r["_head_spouse"] = [set()] * len(r)      # PROB disabled below
    print(f"  [1992] pc-welfare medians by rururb {meds} -> urban={ucode} "
          f"(roster relation/sex corrupted -> HH-only)")
    return r, set()                            # empty head/spouse -> no PROB


def roster_1994():
    import pyreadstat
    rr, _ = pyreadstat.read_sav(
        str(RAW / "wms1994" / "WEL1.SAV"),
        usecols=["CLUSTER", "HHNUMBER", "SERNUMB", "RELATION", "SEX", "AGE"])
    h, _ = pyreadstat.read_sav(
        str(RAW / "wms1994" / "1994WMSHouseholdData.SAV"),
        usecols=["CLUSTER", "HHNUMBER", "HH_EXPEN", "FWTA", "URBRUR"])
    hh = pd.DataFrame({
        "weight": _num(h.FWTA).to_numpy(),
        "hh_welfare": _num(h.HH_EXPEN).to_numpy(),
        "urban": (_num(h.URBRUR) == 2).astype(int).to_numpy()},
        index=_key(h.CLUSTER, h.HHNUMBER))
    r = pd.DataFrame({
        "hhid": _key(rr.CLUSTER, rr.HHNUMBER),
        "line": _num(rr.SERNUMB).astype("Int64"),
        "age": _num(rr.AGE).where(lambda a: a <= 120, np.nan),
        "female": (_num(rr.SEX) == 2).astype(int),     # 1=M 2=F (labels)
        "relate": _num(rr.RELATION).astype("Int64"),   # 1=Head 2=Spouse
    })
    r = _broadcast_hh(r, hh)
    return r, {1, 2}


def roster_1997():
    rr = pd.read_stata(RAW / "wms1997" / "Fin-cor1.dta",
                       convert_categoricals=False,
                       columns=["cluster", "hhnumber", "serial", "relation",
                                "sex", "age"])
    h = pd.read_stata(RAW / "wms1997" / "Fin-exp97.dta",
                      convert_categoricals=False,
                      columns=["cluster", "hhnumber", "totexp", "rurban",
                               "weights"])
    hh = pd.DataFrame({
        "weight": _num(h.weights).to_numpy(),
        "hh_welfare": _num(h.totexp).to_numpy(),
        "urban": (_num(h.rurban) == 2).astype(int).to_numpy()},
        index=_key(h.cluster, h.hhnumber))
    r = pd.DataFrame({
        "hhid": _key(rr.cluster, rr.hhnumber),
        "line": _num(rr.serial).astype("Int64"),
        "age": _num(rr.age).where(lambda a: a <= 120, np.nan),
        "female": (_num(rr.sex) == 2).astype(int),     # 1=M 2=F (labels)
        "relate": _num(rr.relation).astype("Int64"),   # 1=Head 3=Spouse 4=Child
    })
    r = _broadcast_hh(r, hh)
    return r, {1, 3}                            # spouse code is 3 in 1997


def roster_2005():
    rr = pd.read_stata(
        RAW / "kihbs2005" / "Section B Household Member Information.dta",
        convert_categoricals=False,
        columns=["id_clust", "id_hh", "b_id", "b03", "b04", "b05a"])
    c = pd.read_stata(RAW / "kihbs2005" / "consumption aggregated data.dta",
                      convert_categoricals=False,
                      columns=["id_clust", "id_hh", "hhtexp"])
    a = pd.read_stata(RAW / "kihbs2005" / "Section A Identification.dta",
                      convert_categoricals=False,
                      columns=["id_clust", "id_hh", "rurban", "weight"])
    m = c.merge(a, on=["id_clust", "id_hh"], how="inner")
    hh = pd.DataFrame({
        "weight": _num(m.weight).to_numpy(),
        "hh_welfare": _num(m.hhtexp).to_numpy(),
        "urban": (_num(m.rurban) == 2).astype(int).to_numpy()},
        index=_key(m.id_clust, m.id_hh))
    r = pd.DataFrame({
        "hhid": _key(rr.id_clust, rr.id_hh),
        "line": _num(rr.b_id).astype("Int64"),
        "age": _num(rr.b05a).where(lambda a: a <= 120, np.nan),
        "female": (_num(rr.b04) == 2).astype(int),     # 1=M 2=F (distribution)
        "relate": _num(rr.b03).astype("Int64"),        # 1=Head 2=Spouse
    })
    r = _broadcast_hh(r, hh)
    return r, {1, 2}


def roster_2015():
    rr = pd.read_stata(RAW / "kihbs2015" / "HH_Members_Information.dta",
                       convert_categoricals=False,
                       columns=["clid", "hhid", "b01", "b03", "b04", "b05_yy"])
    c = pd.read_stata(RAW / "kihbs2015" / "Consumption_aggregate.dta",
                      convert_categoricals=False,
                      columns=["clid", "hhid", "ctry_adq", "padqexp",
                               "weight", "resid"])
    hh = pd.DataFrame({
        "weight": _num(c.weight).to_numpy(),
        "hh_welfare": (_num(c.padqexp) * _num(c.ctry_adq)).to_numpy(),
        "urban": (_num(c.resid) == 2).astype(int).to_numpy()},
        index=_key(c.clid, c.hhid))
    r = pd.DataFrame({
        "hhid": _key(rr.clid, rr.hhid),
        "line": _num(rr.b01).astype("Int64"),
        # 999 = missing age (matches ingest); cap at 120
        "age": _num(rr.b05_yy).where(lambda a: a <= 120, np.nan),
        "female": (_num(rr.b04) == 2).astype(int),     # 1=M 2=F (labels)
        "relate": _num(rr.b03).astype("Int64"),        # 1=Head 2=Spouse
    })
    r = _broadcast_hh(r, hh)
    return r, {1, 2}


ROSTER = {1992: roster_1992, 1994: roster_1994, 1997: roster_1997,
          2005: roster_2005, 2015: roster_2015}


# ---------------------------------------------------------------------------
def _prob_mother(r, head_spouse):
    """Egypt-identical blind heuristic, with per-wave head/spouse relate codes."""
    out = pd.Series(-1, index=r.index, dtype=int)
    if not head_spouse or r.female.isna().all():
        return out                              # PROB disabled (e.g. 1992)
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    if kids.empty or women.empty:
        return out
    women["pref"] = women.relate.isin(head_spouse).astype(int)
    j = kids.merge(women, on="hhid", how="inner")
    gap = j.wage - j.cage
    j = j[(gap >= GAP_LO) & (gap <= GAP_HI)].copy()
    if j.empty:
        return out
    j["score"] = j.pref * 1000 - (j.wage - j.cage - GAP_IDEAL).abs()
    j = j.sort_values(["hhid", "clin", "score", "wlin"],
                      ascending=[True, True, False, True])
    pick = j.groupby(["hhid", "clin"], as_index=False).first()[
        ["hhid", "clin", "wlin"]]
    p = r.merge(pick.rename(columns={"clin": "line", "wlin": "_pm"}),
                on=["hhid", "line"], how="left")
    return np.where(r.is_child.eq(1).to_numpy(),
                    p._pm.fillna(-1).to_numpy(), -1).astype(int)


def build(year):
    r, head_spouse = ROSTER[year]()
    r["is_child"] = (r.age <= 17).astype("Int64")
    r["is_child14"] = (r.age <= 14).astype("Int64")
    # is_child must be 0/1 (not NA) for the transport sum; treat missing age as 0
    r["is_child"] = r.is_child.fillna(0).astype(int)
    r["is_child14"] = r.is_child14.fillna(0).astype(int)

    # EXACT: no usable mother-id in any Kenyan wave -> -1 everywhere
    r["exact_mother"] = -1
    # PROB: blind heuristic (disabled for HH-only waves via empty head_spouse)
    if year in HH_ONLY:
        r["prob_mother"] = -1
    else:
        r["prob_mother"] = _prob_mother(r, head_spouse)

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    out["line"] = out.line.astype(int)
    out["relate"] = out.relate.astype("Int64")
    # keep only households that survive the ingest's hh-level filters (weight>0,
    # members>0, welfare>=0) so roster hh set == hh_ken parquet hh set
    out = out[(out.weight > 0) & (out.hh_welfare >= 0)].reset_index(drop=True)
    out.to_parquet(CLEAN / f"roster_{ISO}_{year}.parquet")

    _verify(year, out)
    return out


def _verify(year, out):
    """Roster household aggregates must match hh_ken_{year}.parquet within ~1%."""
    hp = pd.read_parquet(CLEAN / f"hh_{ISO}_{year}.parquet")
    ag = out.groupby("hhid").agg(n_kids=("is_child", "sum"),
                                 n_members=("line", "size"),
                                 weight=("weight", "first")).reset_index()
    # align to the frozen hh set (roster restricted to hh present in parquet)
    common = ag.merge(hp[["hhid"]], on="hhid", how="inner")
    r_pop = (ag.weight * ag.n_members).sum()
    r_kph = np.average(ag.n_kids, weights=ag.weight)
    h_pop = (hp.weight * hp.n_members).sum()
    h_kph = np.average(hp.n_kids, weights=hp.weight)
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(r_pop - h_pop) / h_pop * 100
    dkph = abs(r_kph - h_kph) / h_kph * 100
    ok = (dpop <= 1.0) and (dkph <= 1.0)
    flag = "HH-only (no PROB)" if year in HH_ONLY else f"PROB-linked {pr/max(nk,1)*100:4.1f}%"
    print(f"{year}: {len(out):>7,} persons | hh {ag.hhid.nunique():>5,} "
          f"(of {len(hp):,} in parquet; matched {len(common):,}) | "
          f"children {nk:>6,} | {flag} | female="
          f"{out.female.mean() if out.female.notna().any() else float('nan'):.3f} | EXACT=n/a")
    print(f"      pop  roster {r_pop/1e6:7.3f}M  vs hh {h_pop/1e6:7.3f}M  (d={dpop:.2f}%)")
    print(f"      k/hh roster {r_kph:7.4f}   vs hh {h_kph:7.4f}   (d={dkph:.2f}%)   "
          f"{'OK' if ok else '*** MISMATCH >1% ***'}")
    if not ok:
        print(f"      WARNING {ISO} {year}: aggregates off >1% — investigate before use",
              file=sys.stderr)


if __name__ == "__main__":
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or WAVES
    for y in only:
        build(y)
    print("done -> data/clean/roster_ken_*.parquet")
