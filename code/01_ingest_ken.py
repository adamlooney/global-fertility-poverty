"""01_ingest_ken.py — Kenya WMS 1994/1997 + KIHBS 2005-06 + 2015-16.

PIP anchors 1994c, 1997c (WMS = PIP's source), 2005c, 2015c (KIHBS).
WMS waves added 2026-06-12 (KNBS NADA backfill batch 2):
  1994: 1994WMSHouseholdData.SAV one-stop hh file (CLUSTER+HHNUMBER key,
        HH_EXPEN = total food+nonfood expenditure, MEMBERS, FWTA cluster
        weights, URBRUR) + WEL1.SAV roster (same key, AGE).
  1997: Fin-exp97.dta household-level (cluster+hhnumber, totexp, rurban,
        weights) + Fin-cor1.dta person core (age).
  WMS1 1992 on disk (rt192 roster / rt292 food / rt392 income, converted
  from old Stata) — welfare aggregate must be assembled; deferred.
  KCHS 2020 on disk has NO consumption/weights in the PUF — unusable.
  2005: roster "Section B Household Member Information.dta" (id_hh, b05a
        age); welfare = hhtexp from "consumption aggregated data.dta";
        weight + rurban (1=rural 2=urban) from "Section A Identification".
  2015: roster HH_Members_Information (clid+hhid key, b05_yy age, 999 =
        missing); Consumption_aggregate (padqexp per-adult-equivalent
        expenditure x ctry_adq = total, weight, resid 1=rural 2=urban).

Output: data/clean/hh_ken_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ken"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _kids(roster, key, age):
    a = _num(roster[age]).where(lambda x: x <= 120, np.nan)
    g = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                     index=key).groupby(level=0)
    return pd.DataFrame({"n_members": g._o.size(), "n_kids": g._k.sum()})


def _finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"KEN {year}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc exp "
          f"KSh{np.average(out.welfare/out.n_members, weights=pw):,.0f}")
    return out


def ingest_2005():
    # KEY = id_clust + id_hh (id_hh alone has only 10 distinct values!)
    r = pd.read_stata(RAW / "kihbs2005" / "Section B Household Member Information.dta",
                      convert_categoricals=False,
                      columns=["id_clust", "id_hh", "b05a"])
    rkey = (r.id_clust.astype("Int64").astype(str) + "_"
            + r.id_hh.astype("Int64").astype(str))
    kids = _kids(r, rkey, "b05a")
    c = pd.read_stata(RAW / "kihbs2005" / "consumption aggregated data.dta",
                      convert_categoricals=False,
                      columns=["id_clust", "id_hh", "hhsize", "hhtexp"])
    a = pd.read_stata(RAW / "kihbs2005" / "Section A Identification.dta",
                      convert_categoricals=False,
                      columns=["id_clust", "id_hh", "rurban", "weight"])
    hh = c.merge(a, on=["id_clust", "id_hh"], how="inner")
    base = pd.DataFrame({
        "weight": _num(hh.weight).to_numpy(),
        "welfare": _num(hh.hhtexp).to_numpy(),
        "urban": (_num(hh.rurban) == 2).astype(int).to_numpy(),
        "hhsize": _num(hh.hhsize).to_numpy()},
        index=hh.id_clust.astype("Int64").astype(str) + "_"
        + hh.id_hh.astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [2005] matched {len(df)/len(hh):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2005)


def ingest_2015():
    r = pd.read_stata(RAW / "kihbs2015" / "HH_Members_Information.dta",
                      convert_categoricals=False, columns=["clid", "hhid", "b05_yy"])
    key = r.clid.astype("Int64").astype(str) + "_" + r.hhid.astype("Int64").astype(str)
    kids = _kids(r, key, "b05_yy")
    c = pd.read_stata(RAW / "kihbs2015" / "Consumption_aggregate.dta",
                      convert_categoricals=False,
                      columns=["clid", "hhid", "hhsize", "ctry_adq",
                               "padqexp", "weight", "resid"])
    base = pd.DataFrame({
        "weight": _num(c.weight).to_numpy(),
        "welfare": (_num(c.padqexp) * _num(c.ctry_adq)).to_numpy(),
        "urban": (_num(c.resid) == 2).astype(int).to_numpy(),
        "hhsize": _num(c.hhsize).to_numpy()},
        index=c.clid.astype("Int64").astype(str) + "_"
        + c.hhid.astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [2015] matched {len(df)/len(c):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 2015)


def ingest_1994():
    import pyreadstat
    r, _ = pyreadstat.read_sav(str(RAW / "wms1994" / "WEL1.SAV"),
                               usecols=["CLUSTER", "HHNUMBER", "AGE"])
    rkey = (_num(r.CLUSTER).astype("Int64").astype(str) + "_"
            + _num(r.HHNUMBER).astype("Int64").astype(str))
    kids = _kids(r, rkey, "AGE")
    h, _ = pyreadstat.read_sav(str(RAW / "wms1994" / "1994WMSHouseholdData.SAV"),
                               usecols=["CLUSTER", "HHNUMBER", "HH_EXPEN",
                                        "MEMBERS", "FWTA", "URBRUR"])
    base = pd.DataFrame({
        "weight": _num(h.FWTA).to_numpy(),
        "welfare": _num(h.HH_EXPEN).to_numpy(),
        "urban": (_num(h.URBRUR) == 2).astype(int).to_numpy(),  # verify below
        "hhsize": _num(h.MEMBERS).to_numpy()},
        index=_num(h.CLUSTER).astype("Int64").astype(str) + "_"
        + _num(h.HHNUMBER).astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [1994] matched {len(df)/len(h):.3f}; size==MEMBERS "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 1994)


def ingest_1997():
    c = pd.read_stata(RAW / "wms1997" / "Fin-cor1.dta",
                      convert_categoricals=False,
                      columns=["cluster", "hhnumber", "age"])
    ckey = (c.cluster.astype("Int64").astype(str) + "_"
            + c.hhnumber.astype("Int64").astype(str))
    kids = _kids(c, ckey, "age")
    h = pd.read_stata(RAW / "wms1997" / "Fin-exp97.dta",
                      convert_categoricals=False,
                      columns=["cluster", "hhnumber", "totexp", "rurban",
                               "weights", "members"])
    base = pd.DataFrame({
        "weight": _num(h.weights).to_numpy(),
        "welfare": _num(h.totexp).to_numpy(),
        "urban": (_num(h.rurban) == 2).astype(int).to_numpy(),
        "hhsize": _num(h.members).to_numpy()},
        index=h.cluster.astype("Int64").astype(str) + "_"
        + h.hhnumber.astype("Int64").astype(str))
    df = kids.join(base, how="inner")
    print(f"  [1997] matched {len(df)/len(h):.3f}; size==hhsize "
          f"{(df.n_members - df.hhsize).abs().le(0).mean():.3f}")
    return _finalize(df, 1997)


def ingest_1992():
    """WMS1 1992 (KNBS rt-files, StataMP-converted). Aggregate built from
    rt292 (annual KSh): monthly food cols x12 (the *wee weekly columns
    measure the same flows — mon/wee ratios ~3-4 — and are NOT added);
    oilsandf/roots/cookfuel treated monthly; school items + insurance +
    clothing + healthye annual; monthly nonfood x12; own-consumption =
    the monthly column of the foodcrop/cashcrop pairs x12; durables
    excluded. Recall classification by magnitude analysis (no
    questionnaire in release) — item-weight, not rank, risk; anchored.
    Roster rt192 (age, wgt person weights -> hh weight = first, rururb)."""
    base = RAW / "wms1992" / "converted"
    d = pd.read_stata(base / "rt292.dta", convert_categoricals=False)
    key = (d.cluster.astype("Int64").astype(str) + "_"
           + d.hholdno.astype("Int64").astype(str))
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
    welfare = wel.groupby(key).sum()

    r = pd.read_stata(base / "rt192.dta", convert_categoricals=False,
                      columns=["cluster", "hholdno", "age", "wgt", "rururb"])
    rkey = (r.cluster.astype("Int64").astype(str) + "_"
            + r.hholdno.astype("Int64").astype(str))
    kids = _kids(r, rkey, "age")
    aux = pd.DataFrame({"_w": _num(r.wgt).to_numpy(),
                        "_u": _num(r.rururb).to_numpy()}, index=rkey)
    g = aux.groupby(level=0).first()
    df = kids.join(g, how="inner").join(welfare.rename("welfare"),
                                        how="inner")
    # rururb coding check by pc-welfare medians
    pc = df.welfare / df.n_members
    meds = {int(v): pc[df._u == v].median() for v in sorted(df._u.dropna().unique())}
    ucode = max(meds, key=meds.get)
    df["urban"] = (df._u == ucode).astype(int)
    df["weight"] = df._w
    print(f"  [1992] pc-welfare medians by rururb {meds} -> urban={ucode}")
    return _finalize(df, 1992)


INGEST = {1992: ingest_1992, 1994: ingest_1994, 1997: ingest_1997,
          2005: ingest_2005, 2015: ingest_2015}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        out = INGEST[year]()
        out.to_parquet(CLEAN / f"hh_ken_{year}.parquet", index=False)


if __name__ == "__main__":
    main()
