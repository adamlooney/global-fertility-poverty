"""01_ingest_per.py — Peru ENAHO + ENNIV -> harmonized household tables.

ENAHO waves: 2004, 2010, 2016, 2023 (Metodologia ACTUALIZADA; INEI codes
280/279/546/906). Welfare = inghog1d (INCOME — PIP Peru is income 1997+).
Kids = roster members aged 0-17 (p208a), members only (p204==1). Urban =
estrato 1-5.

ENNIV waves (added 2026-06-12, WB LSMS backfill; PIP anchors 1985c and
1994c — CONSUMPTION; no PIP row for 1991, so that wave stays out):
  1985: converted/EXPEND.DTA one-stop (hhid, hhsize, kids06+kids712+
        kids1317 = kids 0-17 directly, thhexp = total real monthly hh
        consumption, regtype 1=Lima 2-4=urban coast/sierra/selva
        5-7=rural — mapping verified vs natreg + pc-exp levels).
        SELF-WEIGHTING (no weight var anywhere in release) -> weight=1.
  1994: converted/GASHOG94.DTA (segmento+vivienda+hogar key, gastot,
        _weight_ relative weights) + REG02 roster (b03 age) + REG01
        (a06 1=urban 2=rural).
ENNIV is a DIFFERENT survey from ENAHO and the welfare concept differs
(consumption vs income) — chain pairs within concept; the 1994->2004
pair crosses both breaks exactly where PIP's own series does (flag).

Output: data/clean/hh_per_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "per"
CLEAN = ROOT / "data" / "clean"

CODES = {2004: 280, 2010: 279, 2016: 546, 2023: 906}
KEYS = ["conglome", "vivienda", "hogar"]


def find(year: int, code: int, module: str, pattern: str) -> Path:
    folder = RAW / f"enaho{year}" / f"modulo{module}" / f"{code}-Modulo{module}"
    hits = sorted(folder.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"{folder}/{pattern}")
    # prefer plain over -12g variants
    plain = [h for h in hits if "12g" not in h.name.lower()]
    return (plain or hits)[0]


def norm_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Survey files mix zero-padded and space-padded id strings ('0005' vs '   5')."""
    for k in KEYS:
        df[k] = (df[k].astype(str).str.strip().str.lstrip("0").replace("", "0"))
    return df


def ingest(year: int, code: int) -> pd.DataFrame:
    sumaria = pd.read_stata(find(year, code, "34", "sumaria-*.dta"),
                            convert_categoricals=False)
    sumaria.columns = [c.lower() for c in sumaria.columns]
    sumaria = norm_keys(sumaria)
    roster = pd.read_stata(find(year, code, "02", "enaho01-*-200.dta"),
                           convert_categoricals=False,
                           columns=None)
    roster.columns = [c.lower() for c in roster.columns]
    roster = norm_keys(roster)
    member = roster[pd.to_numeric(roster.p204, errors="coerce") == 1].copy()
    member["_kid"] = (pd.to_numeric(member.p208a, errors="coerce") <= 17).astype(int)
    kids = member.groupby(KEYS)["_kid"].agg(n_kids="sum", n_roster="count").reset_index()

    df = sumaria.merge(kids, on=KEYS, how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_members"] = pd.to_numeric(df.mieperho, errors="coerce")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    wcol = "factor07" if "factor07" in df.columns else "factor"
    df["weight"] = pd.to_numeric(df[wcol], errors="coerce")
    df["welfare"] = pd.to_numeric(df.inghog1d, errors="coerce")  # income: PIP Peru is income-based 1997+
    df["urban"] = (pd.to_numeric(df.estrato, errors="coerce") <= 5).astype(int)
    df["hhid"] = (df.conglome.astype(str) + "_" + df.vivienda.astype(str) + "_"
                  + df.hogar.astype(str))
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]

    rd = (df.n_roster - df.n_members).abs()
    pop = (out.weight * out.n_members).sum() / 1e6
    print(f"PER {year}: {len(out):,} households | weighted pop {pop:.1f}M | "
          f"kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | "
          f"hh size {np.average(out.n_members, weights=out.weight):.2f} | "
          f"urban {np.average(out.urban, weights=out.weight):.2f} | "
          f"roster-vs-mieperho mismatch>0: {(rd.dropna() > 0).mean():.1%}")
    return out


def _print_val(out, year, tag=""):
    pw = out.weight * out.n_members
    print(f"PER {year}{tag}: {len(out):,} households | weighted pop "
          f"{pw.sum()/1e6:.1f}M | kids/hh "
          f"{np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | pc welfare "
          f"{np.average(out.welfare/out.n_members, weights=pw):,.0f}")


def ingest_1985() -> pd.DataFrame:
    e = pd.read_stata(RAW / "enniv1985" / "converted" / "EXPEND.DTA",
                      convert_categoricals=False,
                      columns=["hhid", "hhsize", "kids06", "kids712",
                               "kids1317", "thhexp", "regtype"])
    df = pd.DataFrame({
        "hhid": e.hhid.astype(str),
        "weight": 1.0,  # self-weighting sample; no weight var in release
        "n_kids": (pd.to_numeric(e.kids06, errors="coerce").fillna(0)
                   + pd.to_numeric(e.kids712, errors="coerce").fillna(0)
                   + pd.to_numeric(e.kids1317, errors="coerce").fillna(0))
        .astype(int),
        "n_members": pd.to_numeric(e.hhsize, errors="coerce"),
        "welfare": pd.to_numeric(e.thhexp, errors="coerce"),
        "urban": (pd.to_numeric(e.regtype, errors="coerce") <= 4).astype(int),
    })
    df["n_kids"] = df[["n_kids", "n_members"]].min(axis=1).astype(int)
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.n_members > 0) & (out.welfare >= 0)]
    _print_val(out, 1985, " (ENNIV, unweighted)")
    return out


def ingest_1994() -> pd.DataFrame:
    base = RAW / "enniv1994" / "converted"
    K = ["segmento", "vivienda", "hogar"]

    def key(d):
        return (d.segmento.astype(str).str.strip() + "_"
                + d.vivienda.astype(str).str.strip() + "_"
                + d.hogar.astype(str).str.strip())

    g = pd.read_stata(base / "GASHOG94.DTA", convert_categoricals=False,
                      columns=K + ["gastot", "_weight_"])
    r2 = pd.read_stata(base / "REG02.DTA", convert_categoricals=False,
                       columns=K + ["b03", "b09"])
    # b09 MIEMBRO: keep members (1/NaN)
    r2 = r2[(pd.to_numeric(r2.b09, errors="coerce") == 1) | r2.b09.isna()]
    a = pd.to_numeric(r2.b03, errors="coerce").where(lambda x: x <= 120)
    gr = pd.DataFrame({"_o": 1, "_k": (a <= 17).astype(int).to_numpy()},
                      index=key(r2)).groupby(level=0)
    kids = pd.DataFrame({"n_members": gr._o.size(), "n_kids": gr._k.sum()})

    r1 = pd.read_stata(base / "REG01.DTA", convert_categoricals=False,
                       columns=K + ["a06"])
    urb = pd.Series((pd.to_numeric(r1.a06, errors="coerce") == 1)
                    .astype(int).to_numpy(), index=key(r1)).groupby(level=0).first()

    hh = pd.DataFrame({
        "welfare": pd.to_numeric(g.gastot, errors="coerce").to_numpy(),
        "weight": pd.to_numeric(g["_weight_"], errors="coerce").to_numpy()},
        index=key(g))
    df = kids.join(hh, how="inner").join(urb.rename("urban"), how="left")
    print(f"  [1994] gashog x roster matched {len(df):,} of {len(hh):,}")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df = df.reset_index(names="hhid")
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    _print_val(out, 1994, " (ENNIV)")
    return out


ENNIV = {1985: ingest_1985, 1994: ingest_1994}


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or None
    for year, fn in ENNIV.items():
        if only and year not in only:
            continue
        try:
            fn().to_parquet(CLEAN / f"hh_per_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"PER {year} FAILED: {e}", file=sys.stderr)
    for year, code in CODES.items():
        if only and year not in only:
            continue
        try:
            out = ingest(year, code)
            out.to_parquet(CLEAN / f"hh_per_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"PER {year} FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
