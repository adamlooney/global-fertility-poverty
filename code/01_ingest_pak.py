"""01_ingest_pak.py — Pakistan HIES -> harmonized household tables.

Waves: 2004-05, 2010-11, 2015-16, 2018-19, 2024 (PBS Stata files; PIP
Pakistan = consumption from exactly this survey).

Welfare: household monthly consumption computed from item-level files.
Monthlyization by PBS code-band convention (uniform within wave):
  4-digit item codes  = fortnightly food   -> x 26/12
  5-digit item codes  = monthly nonfood    -> x 1
  6-digit item codes  = annual nonfood     -> / 12
Subtotal rows (itc % 1000 == 0, verified additive in 2018) are dropped.
2004 splits food (secl1_3, sec L1 fortnight / L2-L3 month) from nonfood
(secl4_5: lc2 = monthly-recall value, lc4/lc6/lc8 = annual recalls -> /12).
The recall-mix approximation only affects relative item weights; levels are
PIP-anchored downstream. Kids = roster age 0-17. Urban from region labels.

Output: data/clean/hh_pak_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pak"
CLEAN = ROOT / "data" / "clean"

F2M = 26.0 / 12.0   # fortnight -> month


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _monthly_factor(itc):
    """PBS item-code bands: 4-digit fortnightly, 5-digit monthly, 6-digit annual."""
    itc = np.asarray(itc)
    return np.where(itc < 10000, F2M, np.where(itc < 100000, 1.0, 1.0 / 12.0))


def _sum_qv(path, value_cols, sec_col=None, sec_factors=None):
    """Sum item values per household with code-band monthlyization."""
    df = pd.read_stata(path, convert_categoricals=False)
    df["hhcode"] = _num(df.hhcode)
    itc = _num(df["itc"]).fillna(-1).astype(np.int64)
    keep = (itc > 0) & (itc % 1000 != 0)          # drop subtotal rows
    df, itc = df[keep], itc[keep]
    val = sum(_num(df[c]).fillna(0) for c in value_cols)
    if sec_col is not None:                        # 2004 food: factor by section
        fac = df[sec_col].astype(str).str.strip().map(sec_factors).fillna(1.0)
    else:
        fac = _monthly_factor(itc)
    return (val * fac).groupby(df.hhcode).sum()


def _roster(path, age_col, weight_col, region_col, urban_label="urban"):
    r = pd.read_stata(path, convert_categoricals=True)
    r["hhcode"] = _num(r.hhcode)
    r["_age"] = _num(r[age_col])
    region = r[region_col].astype(str).str.strip().str.lower()
    r["_urban"] = (region == urban_label).astype(int)
    if r._urban.sum() == 0:                        # numeric coding fallback
        r["_urban"] = (_num(r[region_col]) == 1).astype(int)
    g = r.groupby("hhcode")
    hh = pd.DataFrame({
        "n_members": g["_age"].size(),
        "n_kids": g["_age"].apply(lambda a: (a <= 17).sum()),
        "weight": g[weight_col].first(),
        "urban": g["_urban"].first(),
    })
    return hh


WAVES = {
    2004: {
        "roster": ("hies2004/sec_b0.dta", "sbq04", "weight", "region"),
        "food": ("hies2004/secl1_3.dta", ["v1", "v2", "v3", "v4"], "sec",
                 {"L1": F2M, "L2": 1.0, "L3": 1.0}),
        "nonfood_lc": "hies2004/secl4_5.dta",
    },
    2010: {
        "roster": ("hies2010/data in stata/plist.dta", "age", "weight", "region"),
        "qv": [("hies2010/data in stata/sec_Labcde.dta", ["v1","v2","v3","v4"])],
    },
    2015: {
        "roster": ("hies2015/data_stata_2015-16/plist.dta", "age", "weights",
                   "region"),
        "qv": [("hies2015/data_stata_2015-16/sec_4abcde.dta",
                ["v1", "v2", "v3"])],
        "annual_value": "hies2015/data_stata_2015-16/sec_5a.dta",
    },
    2018: {
        "roster": ("hies2018/data_in_stata/plist.dta", "age", "weights",
                   "region"),
        "qv": [("hies2018/data_in_stata/sec_6a.dta", ["v1","v2","v3","v4"])],
    },
    2024: {
        "roster": ("hies2024/Stata data/plist_roster.dta", "s1aq51", "weight",
                   "region"),
        "qv": [("hies2024/Stata data/sec_6a_consum_exp.dta",
                ["v1", "v2", "v3", "v4"])],
    },
}


def ingest(year: int, cfg: dict) -> pd.DataFrame:
    hh = _roster(RAW / cfg["roster"][0], *cfg["roster"][1:])
    welfare = None
    for path, vcols in cfg.get("qv", []):
        s = _sum_qv(RAW / path, vcols)
        welfare = s if welfare is None else welfare.add(s, fill_value=0)
    if "food" in cfg:
        path, vcols, sc, sf = cfg["food"]
        s = _sum_qv(RAW / path, vcols, sc, sf)
        welfare = s if welfare is None else welfare.add(s, fill_value=0)
    if "nonfood_lc" in cfg:
        nf = pd.read_stata(RAW / cfg["nonfood_lc"], convert_categoricals=False)
        nf["hhcode"] = _num(nf.hhcode)
        # lc2 = monthly-recall value; lc4/lc6/lc8 = annual recalls -> /12
        v = _num(nf.lc2).fillna(0) + (_num(nf.lc4).fillna(0)
                                      + _num(nf.lc6).fillna(0)
                                      + _num(nf.lc8).fillna(0)) / 12.0
        welfare = welfare.add(v.groupby(nf.hhcode).sum(), fill_value=0)
    if "annual_value" in cfg:
        av = pd.read_stata(RAW / cfg["annual_value"], convert_categoricals=False)
        av["hhcode"] = _num(av.hhcode)
        v = _num(av["value"]).fillna(0) / 12.0
        welfare = welfare.add(v.groupby(av.hhcode).sum(), fill_value=0)

    df = hh.merge(welfare.rename("welfare"), left_index=True, right_index=True,
                  how="left")
    match = df.welfare.notna().mean()
    assert match > 0.97, f"PAK {year}: welfare merge rate {match:.1%}"
    df = df.reset_index()
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["hhid"] = df.hhcode.astype("Int64").astype(str)
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"PAK {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.0f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | hh size "
          f"{np.average(out.n_members, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc exp "
          f"Rs {np.average(out.welfare/out.n_members, weights=pw):,.0f}/mo")
    return out


def ingest_1991():
    """PIHS 1991 (WB LSMS, converted from pre-v105 Stata). Aggregate built
    from modules (annual Rs):
      food purchases  f12a: mos12a (#months consumed/yr) x upur12a
                      (amount spent/month) — the survey's own annualization;
      home production f12b2: vqcpd12b (value eaten/day) x dpm12b
                      (days/month) x mcons12b (months/yr);
      nonfood         f11a purch11a (30-day) x 12 + f11b pur11bly
                      (12-month); durables f11c excluded.
    Roster f01a (agey, memb==1). Urban: regions.dta urbrural — coding
    fixed by pc-expenditure levels (urban higher; sample ~50/50 by
    design). SELF-WEIGHTING: no sampling weights in the release (the only
    'weight' var is anthropometric kg) -> weight=1, IFLS/GLSS3 precedent."""
    base = RAW / "pihs1991" / "converted"

    def rd(f, cols):
        return pd.read_stata(base / f, convert_categoricals=False,
                             columns=cols)

    fa = rd("f12a.dta", ["hid", "mos12a", "upur12a"])
    food = (_num(fa.mos12a).fillna(0).clip(0, 12)
            * _num(fa.upur12a).fillna(0)).groupby(
        fa.hid.astype("Int64")).sum()
    fb = rd("f12b2.dta", ["hid", "vqcpd12b", "dpm12b", "mcons12b"])
    own = (_num(fb.vqcpd12b).fillna(0)
           * _num(fb.dpm12b).fillna(0).clip(0, 31)
           * _num(fb.mcons12b).fillna(0).clip(0, 12)
           ).groupby(fb.hid.astype("Int64")).sum()
    na = rd("f11a.dta", ["hid", "purch11a"])
    nf30 = (_num(na.purch11a).fillna(0) * 12.0).groupby(
        na.hid.astype("Int64")).sum()
    nb = rd("f11b.dta", ["hid", "pur11bly"])
    nf12 = _num(nb.pur11bly).fillna(0).groupby(nb.hid.astype("Int64")).sum()

    r = rd("f01a.dta", ["hid", "agey", "memb"])
    r = r[_num(r.memb) == 1]
    a = _num(r.agey).where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=r.hid.astype("Int64")).groupby(level=0)
    df = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})
    for s, nm in [(food, "food"), (own, "own"), (nf30, "nf30"),
                  (nf12, "nf12")]:
        df[nm] = s.reindex(df.index).fillna(0)
    df["welfare"] = df.food + df.own + df.nf30 + df.nf12

    reg = rd("regions.dta", ["hhcode", "urbrural"])
    urb = _num(reg.urbrural).groupby(
        _num(reg.hhcode).astype("Int64")).first()
    df = df.join(urb.rename("urbcode"), how="left")
    # fix coding by expenditure levels: urban pc exp > rural
    pc = df.welfare / df.n_members
    m1, m2 = pc[df.urbcode == 1].median(), pc[df.urbcode == 2].median()
    ucode = 1 if m1 > m2 else 2
    df["urban"] = (df.urbcode == ucode).astype(int)
    print(f"  [1991] pc-exp median by urbrural: 1={m1:,.0f} 2={m2:,.0f} "
          f"-> urban code {ucode}; shares: food "
          f"{df.food.sum()/df.welfare.sum():.2f} own "
          f"{df.own.sum()/df.welfare.sum():.2f} nonfood "
          f"{(df.nf30+df.nf12).sum()/df.welfare.sum():.2f}")
    df["weight"] = 1.0
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"PAK 1991: {len(out):,} households (unweighted) | persons "
          f"{pw.sum()/1e3:.0f}k | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc exp "
          f"Rs {np.average(out.welfare/out.n_members, weights=pw)/12:,.0f}/mo")
    return out


def ingest_1996():
    """HIES 1996-97 (PBS public-use SPSS files; PIP PAK 1996 = consumption from this
    survey). The PUF ships NO design weights (S8 'Weight' is all zero) and PIP reports
    national-only for PAK, so household weights are POST-STRATIFIED to the World Bank
    urban population share (~0.32 in 1996; SP.URB.TOTL.IN.ZS, 1998 census 32.5%): equal
    weights within urban and within rural (HIES is ~self-weighting within stratum), then
    scaled so weighted pop = PIP reporting_pop. Consumption = sum of S3 item values
    (paid S3q02 + wages-in-kind S3q04 + own-produced S3q06 + assistance S3q08); all item
    codes are 4-digit so any uniform recall factor leaves the household ranking unchanged
    and the level is PIP-anchored downstream. Roster (S2): age s2q5, sex s2q4 (1=m,2=f),
    relate s2q2 (1=head,2=spouse,3=child). Region (S8): 1=urban,2=rural (verified by
    pc-consumption: urban 6544 > rural 3330 Rs/mo). hhid = pcode."""
    import pyreadstat
    B = RAW / "hies1996" / "HIES 1996-97"
    URBAN_TARGET = 0.32             # WB SP.URB.TOTL.IN.ZS, Pakistan 1996
    PIP_POP = 140_544_448.0         # PIP reporting_pop, PAK 1996 (cosmetic scale only)

    c, _ = pyreadstat.read_sav(str(B / "S3_consumption/S3_Consumption.sav"),
                               usecols=["pcode", "S3q02", "S3q04", "S3q06", "S3q08"])
    c["hhid"] = c.pcode.astype("int64").astype(str)
    c["val"] = c[["S3q02", "S3q04", "S3q06", "S3q08"]].fillna(0).sum(axis=1)
    welfare = c.groupby("hhid").val.sum().rename("welfare")

    rr, _ = pyreadstat.read_sav(str(B / "S2_roster/S2_roster.sav"),
                                usecols=["pcode", "s2q5"])
    rr["hhid"] = rr.pcode.astype("int64").astype(str)
    a = _num(rr.s2q5).where(lambda x: x <= 120)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=rr.hhid).groupby(level=0)
    hh = pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})

    d8, _ = pyreadstat.read_sav(str(B / "s8_Balance_Sheet/S8_BALANCD.sav"),
                                usecols=["Pcode", "region"])
    d8["hhid"] = d8.Pcode.astype("int64").astype(str)
    reg = _num(d8.region).groupby(d8.hhid).first()
    df = hh.join(welfare, how="inner").join(reg.rename("region"), how="left")
    df["pc"] = df.welfare / df.n_members
    mid = 0.5 * (df.pc[df.region == 1].mean() + df.pc[df.region == 2].mean())
    urb = (df.region == 1).where(df.region.notna(), df.pc > mid)  # impute NA by pc
    df["urban"] = urb.astype(int)

    Pu = float(df.n_members[df.urban == 1].sum())
    Pr = float(df.n_members[df.urban == 0].sum())
    wu = URBAN_TARGET / (1 - URBAN_TARGET) * Pr / Pu
    df["weight"] = np.where(df.urban == 1, wu, 1.0)
    df["weight"] *= PIP_POP / float((df.weight * df.n_members).sum())

    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    out = df.reset_index(names="hhid")[
        ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]
    ].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"PAK 1996: {len(out):,} households | weighted pop {pw.sum()/1e6:.0f}M | "
          f"kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | hh size "
          f"{np.average(out.n_members, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc exp Rs "
          f"{np.average(out.welfare/out.n_members, weights=pw):,.0f}/mo "
          f"[post-stratified weights, target urban {URBAN_TARGET}]")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(WAVES)
    for year in only:
        try:
            if year == 1991:
                out = ingest_1991()
            elif year == 1996:
                out = ingest_1996()
            else:
                out = ingest(year, WAVES[year])
            out.to_parquet(CLEAN / f"hh_pak_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"PAK {year} FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
