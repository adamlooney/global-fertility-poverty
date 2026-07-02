"""01_ingest_ind.py — India NSS CES / HCES -> harmonized household tables.

Waves (survey-year label = PIP reporting convention):
  1987 = NSS 43rd round Sch 1.0 (Jul 1987 - Jun 1988)   [Nesstar-extracted parquet]
  1993 = NSS 50th round Sch 1.0 (Jul 1993 - Jun 1994)   [Nesstar-extracted parquet]
  2004 = NSS 61st round Sch 1.0 (Jul 2004 - Jun 2005)   [MoSPI CSV/Stata exports]
  2011 = NSS 68th round Sch 1.0 Type 1 (Jul 2011 - Jun 2012) [Nesstar-extracted]
  2022 = HCES 2022-23                                    [Nesstar-extracted]
  2023 = HCES 2023-24                                    [MoSPI Stata levels]

Welfare concept: CONSUMPTION (PIP India = consumption).
  NSS 43/50: precomputed household MPCE (URP era) x household size.
  NSS 61: computed URP 30-day aggregate from blocks 5-11, excluding NSS
          subtotal item codes (codes ending in 9; verified additive).
  NSS 68: precomputed MPCE_URP x household size (Type 1 schedule).
  HCES:   official MONTHLY_CONSUMPTION_EXP (MMRP by design; concept break
          vs NSS noted in memo -- PIP anchoring absorbs the level shift).
NSS 38 (1983) is EXCLUDED: digitized data has no person-level roster, so
children per household cannot be counted.

Kids = roster members aged 0-17. Urban: NSS Sector==2, HCES Sector==2.
Output: data/clean/hh_ind_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ind"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# base schema (never changes; the diff gate enforces bit-identity) + best-effort
# enriched columns carried through when a wave computes them (variable_dictionary.md)
BASE7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]
ENRICH = ["n_kids_0_14", "n_own_kids", "n_kids_momlinked", "is_3gen",
          "has_prime_adult", "n_women_1549", "head_age", "head_sex",
          "head_educ_band", "region", "psu", "strata"]


def _finish(df: pd.DataFrame, year: int, label: str) -> pd.DataFrame:
    cols = BASE7 + [c for c in ENRICH if c in df.columns]
    # dropna ONLY on the base schema -> NULL enriched columns never drop a
    # household, so the base-7 stays bit-identical to the pre-enrichment parquet
    out = df[cols].dropna(subset=BASE7)
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    enr = [c for c in ENRICH if c in out.columns]
    if enr:
        cov = {c: f"{out[c].notna().mean():.0%}" for c in enr}
        print(f"  [enrich] {label}: {cov}")
    pop = (out.weight * out.n_members).sum() / 1e6
    print(f"IND {year} ({label}): {len(out):,} households | weighted pop "
          f"{pop:.0f}M | kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | "
          f"hh size {np.average(out.n_members, weights=out.weight):.2f} | "
          f"urban {np.average(out.urban, weights=out.weight):.2f}")
    return out


# ---------------------------------------------------------------- NSS 43 / 50
def ingest_nesstar_nss(year: int, tag: str) -> pd.DataFrame:
    """NSS 43/50: Nesstar-extracted hh-characteristics + person blocks."""
    ex = RAW / tag / "extracted"
    hh = pd.read_parquet(next(ex.glob("blocks_1_*household_characteristics*.parquet")))
    pp = pd.read_parquet(next(ex.glob("block_4_person*.parquet")))
    hh = hh.drop_duplicates("HHID")
    pp = pp.drop_duplicates("Person_key")  # Nesstar export contains exact dupes

    if not any(c in hh.columns for c in ("Old_MPCE", "MPCE", "MPCE_URP")):
        # NSS 50 keeps MPCE in Block 14 (summary of household expenditure)
        b14 = pd.read_parquet(next(ex.glob("block_14_summary*.parquet")))
        hh = hh.merge(b14[["HHID", "MPCE"]].drop_duplicates("HHID"),
                      on="HHID", how="left", validate="1:1")
    mpce_col = next(c for c in ["Old_MPCE", "MPCE", "MPCE_URP"] if c in hh.columns)
    pp["_age"] = _num(pp["B4_q5"])
    grp = pp.groupby("HHID")["_age"]
    # size() (not count()) so missing-age members still count in n_members;
    # they are classified non-kid (age NaN <= 17 is False)
    roster = pd.DataFrame({"n_members": grp.size(),
                           "n_kids": (grp.apply(lambda a: (a <= 17).sum())),
                           "n_kids_0_14": grp.apply(lambda a: (a <= 14).sum())})
    df = hh.merge(roster, on="HHID", how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_members"] = _num(df.n_members)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    wt_col = next(c for c in ["Wgt", "WGT_SS_Combined", "Wgt_Combined"]
                  if c in df.columns)
    df["weight"] = _num(df[wt_col])
    df["welfare"] = _num(df[mpce_col]) * df.n_members  # household monthly Rs
    df["urban"] = (_num(df.Sector) == 2).astype(int)
    df["hhid"] = df.HHID.astype(str)

    # cross-check roster vs precomputed composition counts where available
    comp = [c for c in ["B4_Adult_Males", "B4_Adult_Females",
                        "B4_Child_Males", "B4_Child_Females"] if c in df.columns]
    if len(comp) == 4:
        tot = sum(_num(df[c]).fillna(0) for c in comp)
        mm = (tot - df.n_members).abs()
        print(f"  [{tag}] roster vs B4 composition counts mismatch>0: "
              f"{(mm > 0).mean():.1%}")
    return _finish(df, year, tag)


# -------------------------------------------------------------------- NSS 61
N61 = RAW / "nss61"
N61_CSV = N61 / "data_csv" / "Household Consumer Expenditure, July 2004 - June 2005_Csv"
N61_DTA = N61 / "data" / "Household Consumer Expenditure, July 2004 - June 2005_Stata"
# block file -> (item-code col, 30-day value col)
N61_BLOCKS = [
    ("Block 5_Monthly consumption of food, pan, tobacco and intoxicants.dta",
     "B5_q1", "B5_q6"),
    ("Block 6_Monthly consumption of fuel  light.dta", "B6_q1", "B6_q6"),
    ("Block 7_Consumption of clothing.dta", "B7_q1", "B7_q4"),
    ("Block 8_Consumption of footwear.dta", "B8_q1", "B8_q4"),
    ("Block 9_Expenditure on education and medical.dta", "B9_q1", "B9_q3"),
    ("Block 10_Monthly expenditure on miscellaneous goods and services "
     "including medical.dta", "B10_q1", "B10_q4"),
    ("Block 11_Expenditure for purchase and construction.dta",
     "B11_q1", "B11_q7"),
]


def ingest_nss61(year: int = 2004) -> pd.DataFrame:
    hh = pd.read_csv(N61_CSV / "Block 3 Part 1_Household Characteristics.csv",
                     low_memory=False, encoding="latin-1")
    hh["HHID"] = hh.HHID.astype(str).str.strip()
    hh = hh.drop_duplicates("HHID")
    pp = pd.read_csv(N61_CSV / "Block 4_Person records.csv",
                     low_memory=False, encoding="latin-1")
    pp["HHID"] = pp.HHID.astype(str).str.strip()
    pp = pp.drop_duplicates("Person_key")
    pp["_age"] = _num(pp["B4_q5"])
    grp = pp.groupby("HHID")["_age"]
    roster = pd.DataFrame({"n_roster": grp.count(),
                           "n_kids": grp.apply(lambda a: (a <= 17).sum()),
                           "n_kids_0_14": grp.apply(lambda a: (a <= 14).sum())})

    # URP 30-day household aggregate: sum item values, excluding NSS
    # subtotal codes (item codes ending in 9 -- verified additive)
    agg = None
    for fname, icol, vcol in N61_BLOCKS:
        b = pd.read_stata(N61_DTA / fname, convert_categoricals=False,
                          columns=["HHID", icol, vcol])
        b["HHID"] = b.HHID.astype(str).str.strip()
        coden = _num(b[icol])
        b = b[coden.notna() & (coden % 10 != 9)]  # NSS subtotal codes end in 9
        s = _num(b[vcol]).fillna(0).groupby(b.HHID).sum()
        agg = s if agg is None else agg.add(s, fill_value=0)
        print(f"  [nss61] {fname[:38]:38s} -> running mean Rs "
              f"{agg.mean():,.0f}")
    df = hh.merge(roster, on="HHID", how="left", validate="1:1") \
           .merge(agg.rename("welfare"), on="HHID", how="left", validate="1:1")
    assert df.n_roster.notna().mean() > 0.99, "nss61 roster merge failed"
    assert df.welfare.notna().mean() > 0.99, "nss61 welfare merge failed"
    df["n_members"] = _num(df["B3_q1"])  # Block 3 q1 = household size
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    # Wgt_Combined = pooled-subsample multiplier / 100 (MLT/200)
    df["weight"] = _num(df["Wgt_Combined"]) * 100.0
    # Sector arrives as the string label in this CSV export
    df["urban"] = df.Sector.astype(str).str.strip().str.lower() \
                    .eq("urban").astype(int)
    df["hhid"] = df.HHID.astype(str)
    rd = (df.n_roster - df.n_members).abs()
    print(f"  [nss61] roster vs B3_q1 size mismatch>0: {(rd.dropna() > 0).mean():.1%}")
    return _finish(df, year, "nss61")


# -------------------------------------------------------------------- NSS 68
def ingest_nss68(year: int = 2011) -> pd.DataFrame:
    # extracted_fixed: d11_nss68_fix.py output (u48 offsets + un-doubled
    # payload columns; the plain `extracted/` run of this block is corrupt)
    ex = RAW / "nss68" / "extracted_fixed"
    l3 = pd.read_parquet(ex / "level3.parquet")
    l2 = pd.read_parquet(ex / "level2.parquet")
    pp = pd.read_parquet(ex / "person.parquet")
    hh = l3.drop_duplicates("HHID").merge(
        l2[["HHID", "HH_Size"]].drop_duplicates("HHID"), on="HHID",
        how="left", validate="1:1")
    pp = pp.drop_duplicates(["HHID", "Person_sr_no"])
    pp["_age"] = _num(pp.Age)
    grp = pp.groupby("HHID")["_age"]
    roster = pd.DataFrame({"n_members": grp.size(),
                           "n_kids": grp.apply(lambda a: (a <= 17).sum()),
                           "n_kids_0_14": grp.apply(lambda a: (a <= 14).sum())})
    df = hh.merge(roster, on="HHID", how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_members"] = _num(df.n_members)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["weight"] = _num(df.Combined_multiplier)
    # MPCE_URP stored with 2 implied decimals ('114900' = Rs 1,149.00)
    df["welfare"] = _num(df.MPCE_URP) / 100.0 * df.n_members
    df["urban"] = (_num(df.Sector) == 2).astype(int)
    df["hhid"] = df.HHID.astype(str)
    rd = (_num(df.HH_Size) - df.n_members).abs()
    print(f"  [nss68] roster vs HH_Size mismatch>0: {(rd.dropna() > 0).mean():.1%}")
    return _finish(df, year, "nss68")


# --------------------------------------------------------------- HCES common
# Recall conversion to monthly (30-day) equivalents, by item-code band.
# Bands recovered from the HCES questionnaire (Vol II): Sec 5 (cereals/pulses/
# sugar-salt, 30d) = 101-159 + 170-179; Sec 6 (milk/veg/fruit/egg-fish-meat/
# oil/spices/beverages, 7d) = 160-169 + 180-279; Sec 7 (processed food, 7d) =
# 280-299; Sec 12 (pan/tobacco, 7d) = 300-329; Sec 8.1 (fuel, 30d) = 331-349;
# Sec 13 (clothing, 365d) = 350-399; Sec 10.1/10.2 (education/hospital, 365d)
# = 400-419; Sec 10.3 (non-hosp medical, 30d) = 420-429; Sec 11 (30d) =
# 430-549 excl. above; Sec 14 (durables, 365d) = handled per-level.
# Item codes ending in 9 are NSS subtotals -> dropped.
W7, W365 = 30.0 / 7.0, 30.0 / 365.0


def _recall_factor_l05(code):  # Sections 5 & 6
    return np.where(((code >= 160) & (code <= 169))
                    | ((code >= 180) & (code <= 279)), W7, 1.0)


def _recall_factor_l09(code):  # Sections 9, 10, 11
    return np.where((code >= 400) & (code <= 419), W365, 1.0)


def _hces_mce(levels: list) -> pd.Series:
    """levels: list of (df, keycols, code_col, value_col, factor) where factor
    is a scalar or callable(code_array)->factors. Returns household MCE."""
    agg = None
    for df, keys, ccol, vcol, factor in levels:
        code = _num(df[ccol])
        keep = code.notna() & (code % 10 != 9)          # drop subtotal rows
        val = _num(df[vcol]).fillna(0)[keep]
        f = factor(code[keep]) if callable(factor) else factor
        s = (val * f).groupby(df.loc[keep, "_hhid"]).sum()
        agg = s if agg is None else agg.add(s, fill_value=0)
    return agg.rename("welfare")


# ----------------------------------------------------------------- HCES 23-24
H23 = RAW / "hces2023" / "data" / "HCES_Data_2023-24_Stata" / "HCES_Data_2023-24_Stata"
HKEYS = ["FSU_Serial_No", "Sector", "Second_Stage_Stratum_No",
         "Sample_Household_No"]
H23_ITEM_LEVELS = [
    # file, code col, value col, recall factor
    ("LEVEL - 05 ( Sec 5  6).dta", "Item_Code", "Total_Consumption_Value",
     _recall_factor_l05),
    ("LEVEL - 06 (Section 7).dta", "Item_Code", "Total_Consumption_Value", W7),
    ("LEVEL - 08 (Section 8_1).dta", "Item_Code_8_1",
     "Total_consumption_value_rs", 1.0),
    ("LEVEL - 09 (Section 9  10  11).dta", "Item_Code_9_1_to_11_4",
     "Value_Rs_9_1_to_11_4", _recall_factor_l09),
    ("LEVEL - 10 (Section 12).dta", "Item_Code_12_series",
     "Total_Consumption_Value_12_serie", W7),
    ("LEVEL - 12 (Section 13).dta", "ITEM_CODE", "VALUE", W365),
    ("Level - 13 (Section 14).dta", "ITEM_CODE", "TOTAL_EXPENDITURE", W365),
]


def _mk_hhid(df, keys):
    return df[keys[0]].astype(str).str.strip().str.cat(
        [df[k].astype(str).str.strip() for k in keys[1:]], sep="_")


def ingest_hces2023(year: int = 2023) -> pd.DataFrame:
    l15 = pd.read_stata(H23 / "LEVEL - 15 (Section 1_1, A2,B2  C2).dta",
                        convert_categoricals=False)
    l02 = pd.read_stata(H23 / "LEVEL - 02 (Section 3).dta",
                        convert_categoricals=False)
    for d in (l15, l02):
        d["_hhid"] = _mk_hhid(d, HKEYS)
    # MCE computed from item levels with recall conversion (the distributed
    # MONTHLY_CONSUMPTION_EXP is the informant's "usual consumption" summary
    # question -- ~2/3 of the computed MCE -- not the official aggregate)
    item_levels = []
    for fname, ccol, vcol, fac in H23_ITEM_LEVELS:
        d = pd.read_stata(H23 / fname, convert_categoricals=False)
        d["_hhid"] = _mk_hhid(d, HKEYS)
        item_levels.append((d, HKEYS, ccol, vcol, fac))
    mce = _hces_mce(item_levels)
    hh = (l15.assign(_size=_num(l15.HOUSEHOLD_SIZE), _w=_num(l15.MULTIPLIER))
              .groupby("_hhid")
              .agg(n_members=("_size", "max"), weight=("_w", "first"),
                   Sector=("Sector", "first"))
              .reset_index())
    hh = hh.merge(mce, left_on="_hhid", right_index=True, how="left",
                  validate="1:1")
    l02["_age"] = _num(l02.Age)
    grp = l02.drop_duplicates(["_hhid", "Person_Serial_No"]) \
             .groupby("_hhid")["_age"]
    roster = pd.DataFrame({"n_roster": grp.count(),
                           "n_kids": grp.apply(lambda a: (a <= 17).sum()),
                           "n_kids_0_14": grp.apply(lambda a: (a <= 14).sum())}) \
        .reset_index()
    df = hh.merge(roster, on="_hhid", how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["weight"] = df.weight / 100.0  # HCES multiplier convention
    df["urban"] = (_num(df.Sector) == 2).astype(int)
    df["hhid"] = df._hhid
    rd = (df.n_roster - df.n_members).abs()
    pw = df.weight * df.n_members
    for u, off in [(0, 4122), (1, 6996)]:  # official 2023-24 MPCE (factsheet)
        m = df.urban == u
        mpce = np.average((df.welfare / df.n_members)[m], weights=pw[m])
        print(f"  [hces2023] computed MPCE {'urban' if u else 'rural'} "
              f"Rs {mpce:,.0f} vs official Rs {off:,} "
              f"({mpce/off*100:.0f}%)")
    print(f"  [hces2023] roster vs HOUSEHOLD_SIZE mismatch>0: "
          f"{(rd.dropna() > 0).mean():.1%}")
    return _finish(df, year, "hces2023")


# ----------------------------------------------------------------- HCES 22-23
H22 = RAW / "hces2022" / "extracted"
H22KEYS = ["fsu", "b1q1pt10", "b1q1pt11", "b1q1pt12"]
H22_ITEM_LEVELS = [
    ("level_05_sec_5_6.parquet", "b5pt1q2", "b5pt1q6", _recall_factor_l05),
    ("level_06_section_7.parquet", "b7pt1q2", "b7pt1q4", W7),
    ("level_08_section_8_1.parquet", "b8pt1q2", "b8pt1q6", 1.0),
    ("level_09_section_9_10_11.parquet", "b9pt1q2", "b9pt1q3",
     _recall_factor_l09),
    ("level_10_section_12.parquet", "b12pt1q2", "b12pt1q6", W7),
    ("level_12_section_13.parquet", "b13pt1q2", "b13pt1q4", W365),
    ("level_13_section_14.parquet", "b14pt1q2", "b14pt1q9", W365),
]


def ingest_hces2022(year: int = 2022) -> pd.DataFrame:
    l01 = pd.read_parquet(H22 / "level_01_section_1_and_1_1.parquet")
    l02 = pd.read_parquet(H22 / "level_02_section_3.parquet")
    l03 = pd.read_parquet(H22 / "level_03.parquet")
    for d in (l01, l02, l03):
        d["_hhid"] = _mk_hhid(d, H22KEYS)
    item_levels = []
    for fname, ccol, vcol, fac in H22_ITEM_LEVELS:
        d = pd.read_parquet(H22 / fname)
        d["_hhid"] = _mk_hhid(d, H22KEYS)
        item_levels.append((d, H22KEYS, ccol, vcol, fac))
    mce = _hces_mce(item_levels)
    hh = (l01.assign(_w=_num(l01["mult"]))
             .groupby("_hhid")
             .agg(weight=("_w", "first"), Sector=("sector", "first"))
             .reset_index())
    hh = hh.merge(l03.assign(_size=_num(l03.b2q2pt1))
                     .groupby("_hhid")["_size"].max().rename("n_members"),
                  on="_hhid", how="left", validate="1:1")
    hh = hh.merge(mce, left_on="_hhid", right_index=True, how="left",
                  validate="1:1")
    l02["_age"] = _num(l02.b3q5)
    grp = l02.drop_duplicates(["_hhid", "b3q1"]).groupby("_hhid")["_age"]
    roster = pd.DataFrame({"n_roster": grp.count(),
                           "n_kids": grp.apply(lambda a: (a <= 17).sum()),
                           "n_kids_0_14": grp.apply(lambda a: (a <= 14).sum())}) \
        .reset_index()
    df = hh.merge(roster, on="_hhid", how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["weight"] = df.weight / 100.0
    df["urban"] = (_num(df.Sector) == 2).astype(int)
    df["hhid"] = df._hhid
    rd = (df.n_roster - df.n_members).abs()
    pw = df.weight * df.n_members
    for u, off in [(0, 3773), (1, 6459)]:  # official 2022-23 MPCE (factsheet)
        m = df.urban == u
        mpce = np.average((df.welfare / df.n_members)[m], weights=pw[m])
        print(f"  [hces2022] computed MPCE {'urban' if u else 'rural'} "
              f"Rs {mpce:,.0f} vs official Rs {off:,} "
              f"({mpce/off*100:.0f}%)")
    print(f"  [hces2022] roster vs Section-2 size mismatch>0: "
          f"{(rd.dropna() > 0).mean():.1%}")
    return _finish(df, year, "hces2022")


WAVES = {
    1987: lambda: ingest_nesstar_nss(1987, "nss43"),
    1993: lambda: ingest_nesstar_nss(1993, "nss50"),
    2004: ingest_nss61,
    2011: ingest_nss68,
    2022: ingest_hces2022,
    2023: ingest_hces2023,
}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(WAVES)
    for year in only:
        try:
            out = WAVES[year]()
            out.to_parquet(CLEAN / f"hh_ind_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"IND {year} FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
