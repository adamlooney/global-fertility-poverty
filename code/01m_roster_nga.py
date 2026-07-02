"""01m_roster_nga.py — person-level roster + mother assignment for Nigeria (GHS/NLSS).

Emits data/clean/roster_nga_{year}.parquet (one row per resident person) for every
wave in runner.COUNTRIES['nga']['waves'] (2010, 2018, 2022). hh_nga_*.parquet is NOT
touched (the frozen household files / results stay valid).

File paths, welfare, weight, urban, and the kid definition are taken EXACTLY from
code/01_ingest_nga.py (Nigeria's authoritative ingest), so this roster's household
aggregates (weighted population, weighted kids/hh) reproduce hh_nga_{year}.parquet.

HHID GOTCHA (critical): 01_ingest_nga.py's `_build` (used for 2010 & 2018) DISCARDS the
raw survey hhid and re-labels households with a POSITIONAL index 0,1,2,... (the row order
after grouping raw hhid as a stripped string and inner-joining the consumption aggregate).
hh_nga_2010/2018.parquet therefore key on '0','1',... not the survey hhid. 2022 instead
keeps the raw survey hhid (e.g. '10001'). 02b_transport_mother.py joins the roster to
hh_{iso}_{year} ON hhid, so the roster MUST carry the SAME hhid the hh file uses. We
rebuild the raw->positional map by replaying `_build`'s deterministic ordering (verified
to reproduce hh_nga welfare exactly, 0 diff) for 2010/2018, and use the raw hhid for 2022.

Mother assignment:
  - EXACT : the survey's own biological-mother line-number, kept only when it resolves to
            a co-resident person. 2010's mother field (s1q29) is ~96% empty -> 2010 is
            PROB-only (exact_mother = -1 there). 2018 (s01q19) and 2022 (s1q26) carry it
            for ~55-56% of persons.
  - PROB  : the SAME mother-id-blind heuristic as Egypt (01m_roster_egy.py). For each child
            (age<=17): among co-resident women aged 15-64 with (woman_age - child_age) in
            [14,45], pick the head's spouse / female head first (relate in {1,2}), else the
            woman whose age gap is closest to 27; tie -> lowest line. No eligible woman ->
            UNRESOLVED (-1, held fixed).

Verified coding (value labels + value distributions, every wave):
  sex:    1=male, 2=female  -> female = (sex == 2)
  relate: 1=head, 2=spouse, 3=own child, ...  -> head/spouse = {1,2}
  age:    completed years; capped at 120 (matches ingest sentinel handling)

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child(0-17), is_child14(0-14), exact_mother (line# or -1), prob_mother (line# or -1).
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)
_ing = _ilu.spec_from_file_location("ingest_nga", str(_here / "01_ingest_nga.py"))
ING = _ilu.module_from_spec(_ing); _ing.loader.exec_module(ING)

ROOT = _here.parent
RAW = ROOT / "data" / "raw" / "nga"
OUT = ROOT / "data" / "clean"
ISO = "nga"
WAVES = list(RUN.COUNTRIES[ISO]["waves"])
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap
FEMALE_CODE = 2                          # sex: 1=male, 2=female (verified all waves)


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------------------
# Per-wave specs mirror 01_ingest_nga.py EXACTLY (paths, age/sex/relate/mother
# variable names, line-number column, weight/welfare/urban for hh aggregates).
# `build_pos` returns the canonical household frame from the ingest PLUS a
# raw-hhid -> hh-file-hhid map so the roster keys match hh_nga_{year}.parquet.
# ---------------------------------------------------------------------------

def _positional_map(roster_raw_hh, age_series, agg, w_col, cons_col, urban_mask):
    """Replay 01_ingest_nga._build's ordering to map raw hhid -> positional hhid.

    Returns a Series indexed by raw (stripped str) hhid with value = positional id
    ('0','1',...). Only households surviving _build's inner join + dropna + filters
    are kept (exactly the rows in hh_nga_{year}.parquet)."""
    age = age_series.where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_age": age, "_k": (age <= 17).astype(int).to_numpy()},
                     index=roster_raw_hh).groupby(level=0)
    kids = pd.DataFrame({"n_members": g._age.size(), "n_kids": g._k.sum()})
    a = agg.copy(); a["_hh"] = a.hhid.astype(str).str.strip()
    hh = a.set_index("_hh")
    df = kids.join(pd.DataFrame({
        "weight": _num(hh[w_col]), "welfare": _num(hh[cons_col]),
        "urban": urban_mask(hh).astype(int), "hhsize": _num(hh.hhsize)}),
        how="inner").reset_index(names="_hh")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["hhid_pos"] = df.index.astype(str)
    out = df[["_hh", "hhid_pos", "weight", "n_members", "welfare"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    return out.set_index("_hh")["hhid_pos"]


def build_2010():
    roster = pd.read_stata(
        RAW / "ghs2010" / "Post Harvest Wave 1" / "Household" /
        "sect1_harvestw1.dta", convert_categoricals=False)
    agg = pd.read_stata(RAW / "ghs2010" / "cons_agg_wave1_visit2.dta",
                        convert_categoricals=False)
    raw_hh = roster.hhid.astype(str).str.strip()
    pos = _positional_map(raw_hh, _num(roster.s1q4), agg, "hhweight", "totcons",
                          lambda h: _num(h.rururb) == 1)
    # household-level weight/welfare/urban keyed by raw hhid (then remapped)
    a = agg.copy(); a["_hh"] = a.hhid.astype(str).str.strip()
    hh = a.set_index("_hh")
    base = pd.DataFrame({
        "weight": _num(hh.hhweight),
        "hh_welfare": _num(hh.totcons),
        "urban": (_num(hh.rururb) == 1).astype(int)})
    r = pd.DataFrame({
        "_hh": raw_hh.to_numpy(),
        "line": _num(roster.indiv).astype("Int64"),
        "age": _num(roster.s1q4).where(lambda x: x <= 120, np.nan),
        "female": (_num(roster.s1q2) == FEMALE_CODE).astype(int),
        "relate": _num(roster.s1q3),
        "mother_raw": -1})                      # s1q29 ~empty -> PROB-only wave
    return r, base, pos


def build_2018():
    roster = pd.read_stata(RAW / "nlss2018" / "Household" / "sect1_roster.dta",
                           convert_categoricals=False)
    agg = pd.read_stata(RAW / "nlss2018" / "Household" / "totcons.dta",
                        convert_categoricals=False)
    raw_hh = roster.hhid.astype(str).str.strip()
    pos = _positional_map(raw_hh, _num(roster.s01q04a), agg, "wt_final",
                          "totcons_adj", lambda h: _num(h.sector) == 1)
    a = agg.copy(); a["_hh"] = a.hhid.astype(str).str.strip()
    hh = a.set_index("_hh")
    base = pd.DataFrame({
        "weight": _num(hh.wt_final),
        "hh_welfare": _num(hh.totcons_adj),
        "urban": (_num(hh.sector) == 1).astype(int)})
    r = pd.DataFrame({
        "_hh": raw_hh.to_numpy(),
        "line": _num(roster.indiv).astype("Int64"),
        "age": _num(roster.s01q04a).where(lambda x: x <= 120, np.nan),
        "female": (_num(roster.s01q02) == FEMALE_CODE).astype(int),
        "relate": _num(roster.s01q03),
        "mother_raw": _num(roster.s01q19)})
    return r, base, pos


def build_2022():
    """2022 keeps the RAW survey hhid in hh_nga_2022.parquet; welfare is BUILT in
    the ingest. Reuse ING.ingest_2022() for the canonical household frame so the
    roster's hh_welfare/weight/urban are identical to the frozen file."""
    base_hh = ING.ingest_2022()                 # canonical hh frame (raw hhid kept)
    base_hh = base_hh.copy()
    base_hh["hhid"] = base_hh.hhid.astype(str).str.strip()
    base = base_hh.set_index("hhid")[["weight", "welfare", "urban"]].rename(
        columns={"welfare": "hh_welfare"})
    pos = pd.Series(base.index.to_numpy(), index=base.index)   # identity map

    roster = pd.read_stata(RAW / "nlss2022" / "2022nlss_sect01_roster.dta",
                           convert_categoricals=False)
    raw_hh = roster.hhid.astype(str).str.strip()
    r = pd.DataFrame({
        "_hh": raw_hh.to_numpy(),
        "line": _num(roster.indiv).astype("Int64"),
        "age": _num(roster.s1q4a).where(lambda x: x <= 120, np.nan),
        "female": (_num(roster.s1q2) == FEMALE_CODE).astype(int),
        "relate": _num(roster.s1q3),
        "mother_raw": _num(roster.s1q26)})
    return r, base, pos


BUILDERS = {2010: build_2010, 2018: build_2018, 2022: build_2022}


def build(year):
    r, base, pos = BUILDERS[year]()
    # keep only persons whose household survived the ingest (present in `pos`)
    r = r[r._hh.isin(pos.index)].copy()
    r["hhid"] = pos.reindex(r._hh).to_numpy()      # remap to hh-file hhid
    # attach household weight / welfare / urban (keyed by raw hhid via base)
    r = r.merge(base, left_on="_hh", right_index=True, how="left")
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)

    # ---- EXACT: survey mother line-number, kept only if co-resident ----------
    mr = _num(r.mother_raw)
    has_id = mr.notna() & (mr > 0)
    if has_id.any():
        lines_by_hh = r.groupby("hhid")["line"].apply(
            lambda s: set(int(x) for x in s.dropna()))
        def _resolves(row):
            s = lines_by_hh.get(row.hhid)
            return bool(s) and (int(row.mother_raw) in s)
        valid = r.is_child.eq(1) & has_id & r.apply(
            lambda row: _resolves(row) if (row.is_child == 1 and
                                           pd.notna(row.mother_raw) and
                                           row.mother_raw > 0) else False, axis=1)
        r["exact_mother"] = np.where(valid, mr, -1).astype(int)
    else:
        r["exact_mother"] = -1

    # ---- PROB: mother-id-blind heuristic (identical to Egypt) ----------------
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

    r["line"] = r.line.astype("Int64")
    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"])
    out = out[(out.weight > 0) & (out.hh_welfare >= 0)].reset_index(drop=True)
    out.to_parquet(OUT / f"roster_{ISO}_{year}.parquet")
    return out


def verify(year, out):
    """Weighted pop + kids/hh from roster vs hh_{iso}_{year}.parquet (target <=1%)."""
    hh = pd.read_parquet(OUT / f"hh_{ISO}_{year}.parquet")
    hr = out.groupby("hhid").agg(weight=("weight", "first"),
                                 n_members=("line", "size"),
                                 n_kids=("is_child", "sum")).reset_index()
    pop_r = float((hr.weight * hr.n_members).sum())
    kph_r = float(np.average(hr.n_kids, weights=hr.weight))
    pop_h = float((hh.weight * hh.n_members).sum())
    kph_h = float(np.average(hh.n_kids, weights=hh.weight))
    nk = int(out.is_child.sum())
    ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    dpop = abs(pop_r - pop_h) / pop_h * 100
    dkph = abs(kph_r - kph_h) / kph_h * 100
    flag = "OK" if (dpop <= 1.0 and dkph <= 1.0) else "**MISMATCH**"
    exs = "PROB-only" if ex == 0 else f"{ex/nk*100:4.1f}%"
    print(f"{year}: {len(out):>7,} persons | hh {len(hr):>6,} | female "
          f"{out.female.mean():.2f} | EXACT-linked {exs} | PROB-linked "
          f"{pr/nk*100:4.1f}%")
    print(f"      pop roster {pop_r/1e6:7.3f}M vs hh {pop_h/1e6:7.3f}M (d={dpop:.2f}%) | "
          f"kids/hh roster {kph_r:.4f} vs hh {kph_h:.4f} (d={dkph:.2f}%)  {flag}")
    return dpop <= 1.0 and dkph <= 1.0


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ok = True
    for y in WAVES:
        o = build(y)
        ok &= verify(y, o)
    print("done -> data/clean/roster_nga_*.parquet" +
          ("" if ok else "  [VERIFY FAILED]"))
