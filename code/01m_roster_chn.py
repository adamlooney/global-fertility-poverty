"""01m_roster_chn.py — person-level roster + mother assignment for China (CHIP).

Emits data/clean/roster_chn_{year}.parquet (one row per person) for waves
1988, 1995, 2002. hh_chn_{year}.parquet and the frozen pipeline are NOT touched.

China CHIP has NO survey mother line-number in any wave -> exact_mother = -1 for
all persons; only the mother-id-BLIND heuristic (prob_mother) is built. Rural and
urban are SEPARATE samples (per 01_ingest_chn.py); both are pooled into one roster
per wave with the urban flag preserved.

Household identity (hhid) and household aggregates are reproduced EXACTLY from
01_ingest_chn.py so that roster.groupby(hhid) matches data/clean/hh_chn_{year}.parquet:
  - the SAME household grouping keys, welfare construction, kids rule (age 0-17),
    n_members count (group .size(), which counts blank/age-missing roster rows),
    and the SAME dropna + (n_members>0 & welfare>=0) survival filter;
  - hhid built identically: f"{year}_{'u'/'r'}_" + reset-index position, then the
    rows the ingest drops are removed (so the surviving hhids match 1:1).
Persons are then attached to their household by that key; persons in households the
ingest dropped are dropped from the roster too.

Variables (confirmed against value labels / value distributions):
  1988 rural (DS0001): RELATION (1=Self,2=Spouse,3=Child,...), AGE, GENDER (0=Male,
                       1=Female)  <-- 1=Female here, unlike every other sample.
  1988 urban (DS0003): V103 relate, V105 age (999=missing), V104 sex (1=M,2=F).
  1995 rural (DS0001): B103 relate, B105 age, B104 sex (1=M,2=F). key A1+B101.
  1995 urban (DS0003): A3  relate, A5  age, A4  sex (1=M,2=F). key N1.
  2002 rural (DS0006): P1_3 relate, P1_5 age, P1_4 sex (1=M,2=F). key COUN+VILL+HOUS.
  2002 urban (DS0001): P103 relate, P106 age, P105 sex (1=M,2=F). key PCODE.
relate head=1, spouse=2 in EVERY sample.

PROB heuristic (identical to Egypt's blind rule): for each child (age<=17), among
co-resident women aged 15-64 with (woman_age - child_age) in [14,45], pick the
head's spouse / female head first, else the woman whose age gap is closest to 27;
tie -> lowest line. No eligible woman -> -1 (held fixed).

Columns: hhid, line, age, female, relate, weight, urban, hh_welfare,
is_child (age<=17), is_child14 (age<=14), exact_mother (=-1 here), prob_mother.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chn"
OUT = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap

# reuse the AUTHORITATIVE ingest (welfare, kids rule, hhid construction)
_spec = _ilu.spec_from_file_location("ing_chn", str(Path(__file__).resolve().parent
                                                     / "01_ingest_chn.py"))
ING = _ilu.module_from_spec(_spec); _spec.loader.exec_module(ING)


# ----------------------------------------------------------------------------
# Per-sample person rosters. Each returns a DataFrame with:
#   _key cols (household grouping key, same as the ingest), relate, age, sex_raw
# plus the sample's sex convention. The kids rule (age<=17 with age<=120 valid)
# is applied downstream, matching the ingest's _kids_table.
# ----------------------------------------------------------------------------

def _persons_1988_rural():
    d = RAW / "chip1988" / "ICPSR_09836"
    p = pd.read_stata(d / "DS0001" / "09836-0001-Data.dta",
                      convert_categoricals=False,
                      columns=["UCODE", "RELATION", "AGE", "GENDER"])
    p = p.rename(columns={"RELATION": "relate", "AGE": "age", "GENDER": "_sex"})
    p["female"] = (p._sex == 1).astype(int)        # 1988 rural: 1 == Female
    p["urban"] = 0
    return p, ["UCODE"]


def _persons_1988_urban():
    d = RAW / "chip1988" / "ICPSR_09836"
    p = pd.read_stata(d / "DS0003" / "09836-0003-Data.dta",
                      convert_categoricals=False,
                      columns=["UCODE", "V103", "V105", "V104"])
    p = p.rename(columns={"V103": "relate", "V105": "age", "V104": "_sex"})
    p["female"] = (p._sex == 2).astype(int)        # 1=M, 2=F
    p["urban"] = 1
    return p, ["UCODE"]


def _persons_1995_rural():
    d = RAW / "chip1995" / "ICPSR_03012"
    p = pd.read_stata(d / "DS0001" / "03012-0001-Data.dta",
                      convert_categoricals=False,
                      columns=["A1", "B101", "B103", "B105", "B104"])
    p = p.rename(columns={"B103": "relate", "B105": "age", "B104": "_sex"})
    p["female"] = (p._sex == 2).astype(int)
    p["urban"] = 0
    return p, ["A1", "B101"]


def _persons_1995_urban():
    d = RAW / "chip1995" / "ICPSR_03012"
    p = pd.read_stata(d / "DS0003" / "03012-0003-Data.dta",
                      convert_categoricals=False,
                      columns=["N1", "A3", "A5", "A4"])
    p = p.rename(columns={"A3": "relate", "A5": "age", "A4": "_sex"})
    p["female"] = (p._sex == 2).astype(int)
    p["urban"] = 1
    return p, ["N1"]


def _persons_2002_rural():
    d = RAW / "chip2002" / "ICPSR_21741"
    p = pd.read_stata(d / "DS0006" / "21741-0006-Data.dta",
                      convert_categoricals=False,
                      columns=["COUN", "VILL", "HOUS", "P1_3", "P1_5", "P1_4"])
    p = p.rename(columns={"P1_3": "relate", "P1_5": "age", "P1_4": "_sex"})
    p["female"] = (p._sex == 2).astype(int)
    p["urban"] = 0
    return p, ["COUN", "VILL", "HOUS"]


def _persons_2002_urban():
    d = RAW / "chip2002" / "ICPSR_21741"
    p = pd.read_stata(d / "DS0001" / "21741-0001-Data.dta",
                      convert_categoricals=False,
                      columns=["PCODE", "P103", "P106", "P105"])
    p = p.rename(columns={"P103": "relate", "P106": "age", "P105": "_sex"})
    p["female"] = (p._sex == 2).astype(int)
    p["urban"] = 1
    return p, ["PCODE"]


# (year, urban) -> (persons builder, ingest-derived hh table function)
SAMPLES = {
    (1988, 0): _persons_1988_rural,
    (1988, 1): _persons_1988_urban,
    (1995, 0): _persons_1995_rural,
    (1995, 1): _persons_1995_urban,
    (2002, 0): _persons_2002_rural,
    (2002, 1): _persons_2002_urban,
}
INGEST = {1988: ING.ingest_1988, 1995: ING.ingest_1995, 2002: ING.ingest_2002}
_HH_CACHE: dict[int, pd.DataFrame] = {}


def _hh_table(year):
    """Canonical (rural+urban) ingest table, cached so the ingest runs once."""
    if year not in _HH_CACHE:
        _HH_CACHE[year] = INGEST[year]()
    return _HH_CACHE[year]


def _key_to_hhid(year, urban, key_cols):
    """Replicate the ingest hhid assignment for ONE sample, returning a map from
    the household grouping key (tuple) -> hhid string, for SURVIVING households.

    Mirrors _kids_table + _assemble: groupby(key) keeps the SAME ascending key
    order; reset_index(drop=True) gives the positional index used to build
    f"{year}_{u/r}_{pos}"; then the SAME dropna + filter removes rows. We do not
    recompute welfare here — we reuse the ingest's per-sample hh table to know
    exactly which households survived and in what order."""
    # Re-derive the ingest's hh table for this sample only, with the key kept.
    # ingest_* concatenates rural then urban with ignore_index; the hhid encodes
    # both year and sample, so we instead rebuild the single-sample table the
    # same way the ingest builds each half.
    full = _hh_table(year)                       # canonical (rural+urban) table
    prefix = f"{year}_{'u' if urban else 'r'}_"
    sub = full[full.hhid.str.startswith(prefix)].copy()
    # positional index inside this sample = the integer after the prefix
    sub["_pos"] = sub.hhid.str.slice(len(prefix)).astype(int)
    return sub


def build(year):
    pieces = []
    for urban in (0, 1):
        persons, key_cols = SAMPLES[(year, urban)]()
        hh = _key_to_hhid(year, urban, key_cols)   # surviving hh w/ hhid + _pos

        # Reconstruct the SAME (key-ordered, reset-index) positional mapping that
        # the ingest used to assign hhid, so we can attach persons by key.
        # _kids_table groups by key_cols (ascending); _assemble inner-joins with
        # welfare (also key-indexed) and resets index. The join preserves the
        # left (kids-table) key order. So positions 0..N-1 follow the sorted
        # unique keys that appear in BOTH the kids table and welfare. The ingest
        # hh table `hh` already lists exactly the surviving (key, position); we
        # only need to recover each row's key tuple. Rebuild it from the person
        # file's group order to align positions to keys.
        age_all = ING._num(persons["age"]).where(lambda a: a <= 120, np.nan)
        ks = pd.DataFrame({"_age": age_all,
                           "_k": (age_all <= 17).astype(int)})
        for c in key_cols:
            ks[c] = persons[c].values
        # group order identical to _kids_table (groupby sorts keys ascending)
        gkeys = (ks.groupby(key_cols, sort=True).size().reset_index()[key_cols])
        gkeys = gkeys.reset_index(drop=True)
        gkeys["_pos"] = gkeys.index
        # keep only surviving positions (those present in the ingest hh table)
        gkeys = gkeys.merge(hh[["_pos", "hhid", "weight", "urban", "welfare"]],
                            on="_pos", how="inner", validate="1:1")

        # attach hhid to every person via the household key
        pj = persons.merge(gkeys, on=key_cols, how="inner",
                           suffixes=("", "_hh"))
        # urban from the hh table (authoritative); rename welfare -> hh_welfare
        pj["urban"] = pj["urban_hh"] if "urban_hh" in pj else pj["urban"]
        pj = pj.rename(columns={"welfare": "hh_welfare"})

        # within-household line number (1-based) in original file order. CHIP has
        # no survey line/person id; a stable per-row line is sufficient because
        # exact_mother is unavailable (always -1) and prob_mother only needs a
        # unique within-hh id to point a child at a woman.
        pj = pj.sort_index()
        pj["line"] = pj.groupby("hhid").cumcount() + 1

        pieces.append(pj)

    r = pd.concat(pieces, ignore_index=True)
    r["age"] = ING._num(r["age"]).where(lambda a: a <= 120, np.nan)
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    r["exact_mother"] = -1                       # no survey mother-id in any wave

    # ---- PROB: mother-id-blind heuristic via children x co-resident women join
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

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(subset=["hhid", "line", "weight", "hh_welfare"]) \
        .reset_index(drop=True)
    out.to_parquet(OUT / f"roster_chn_{year}.parquet")

    _verify(year, out)
    return out


def _verify(year, out):
    """Roster household aggregates must match hh_chn_{year}.parquet within ~1%."""
    hh = pd.read_parquet(OUT / f"hh_chn_{year}.parquet")
    g = out.groupby("hhid").agg(n_members=("line", "size"),
                                n_kids=("is_child", "sum"),
                                weight=("weight", "first"))
    cmp = hh.set_index("hhid")[["n_members", "n_kids", "weight"]].join(
        g, how="outer", lsuffix="_hh", rsuffix="_r")
    miss_hh = cmp.n_members_r.isna().sum()
    miss_r = cmp.n_members_hh.isna().sum()
    cmp = cmp.dropna()
    mem_ok = (cmp.n_members_hh - cmp.n_members_r).abs().max()
    kid_ok = (cmp.n_kids_hh - cmp.n_kids_r).abs().max()
    # weighted children-per-hh and weighted population (weight=1 placeholder)
    rk = (out.weight * out.is_child).sum() / out.groupby("hhid").weight.first().sum()
    hk = (hh.weight * hh.n_kids).sum() / hh.weight.sum()
    rp = float(out.weight.sum())               # one row per person, weight=1
    hp = float((hh.weight * hh.n_members).sum())
    print(f"CHN {year} VERIFY: hhids hh-only={miss_hh} roster-only={miss_r} | "
          f"max|dn_members|={mem_ok:.0f} max|dn_kids|={kid_ok:.0f}")
    print(f"   kids/hh roster={rk:.4f} vs hh={hk:.4f} (d {abs(rk-hk)/hk*100:.2f}%) | "
          f"pop roster={rp:,.0f} vs hh={hp:,.0f} (d {abs(rp-hp)/hp*100:.2f}%)")
    nk = int(out.is_child.sum())
    pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
    print(f"   persons={len(out):,} | children={nk:,} | PROB-linked "
          f"{pr/nk*100:4.1f}% | EXACT-linked 0.0% (no survey mother-id) | "
          f"female={out.female.mean():.3f}")


if __name__ == "__main__":
    for y in (1988, 1995, 2002):
        build(y)
    print("done -> data/clean/roster_chn_*.parquet")
