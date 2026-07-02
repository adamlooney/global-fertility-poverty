"""01_ingest_bra.py — Brazil PNAD / PNADC -> harmonized household tables.

Waves: PNAD 1981, 1990, 2001, 2014 + PNADC 2023 visita 1. PIP Brazil is
INCOME-based (PNAD / PNADC-E1) and has anchor rows for all five years.

Welfare = household monthly income:
  1981/1990: V410 "RENDA MENSAL DOMICILIAR" read straight off the household
             record of the mixed fixed-width file (record type 1 at pos 25
             [1981] / 22 [1990]); person records (type 3) give ages.
             All-9s = "sem declaracao" -> missing (household dropped).
  2001/2014: DOM file V4614 (renda mensal domiciliar); PES file gives ages.
             Roster excludes V0402 in {6,7,8} (pensionista, empregado
             domestico, parente do empregado) per the IBGE income concept.
  2023:      PNADC visita-1 person file; household income = sum of VD4022
             (effective income, all sources) over members with V2005 not in
             {17,18,19}; weight V1032; key UPA+V1008+V1014.

Positions verified against the IBGE layout dictionaries (Word .DOC layouts
for 1981/1990 converted via Word COM; SAS INPUT files for 2001/2014; xls
dictionary for 2023). Old-PNAD coverage excludes the rural North (flagged;
PIP anchors are to the same PNAD).

Output: data/clean/hh_bra_{year}.parquet + validation prints.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bra"
CLEAN = ROOT / "data" / "clean"


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _ingest_old(year, path, key_w, type_pos, hh_spec, p_spec, urb_codes):
    """1981/1990 mixed-record fixed-width files. Positions are 1-based."""
    hh_rows, p_rows = [], []
    with open(path, "rb") as fh:
        for line in fh:
            t = chr(line[type_pos - 1]) if len(line) > type_pos else "?"
            key = line[:key_w].decode("ascii", "replace")
            if t == "1":
                vals = [line[a - 1:a - 1 + w].decode("ascii", "replace")
                        for a, w in hh_spec]          # situ, weight, npers, renda
                hh_rows.append((key, *vals))
            elif t == "3":
                a, w = p_spec                          # age
                p_rows.append((key, line[a - 1:a - 1 + w].decode("ascii", "replace")))
    hh = pd.DataFrame(hh_rows, columns=["hhid", "situ", "weight", "npers", "renda"])
    pp = pd.DataFrame(p_rows, columns=["hhid", "age"])
    hh["weight"] = _num(hh.weight)
    hh["urban"] = _num(hh.situ).isin(urb_codes).astype(int)
    renda = _num(hh.renda)
    nines = 10 ** hh_spec[3][1] - 1                    # all-9s = sem declaracao
    hh["welfare"] = renda.where(renda != nines, np.nan)
    age = _num(pp.age).where(lambda a: a <= 120, np.nan)
    g = pd.DataFrame({"_age": age, "_k": (age <= 17).astype(int)}).groupby(pp.hhid)
    kids = pd.DataFrame({"n_members": g._age.size(), "n_kids": g._k.sum()})
    df = hh.set_index("hhid").join(kids, how="inner")
    chk = (df.n_members - _num(df.npers)).abs()
    print(f"  [{year}] roster vs V107 size match: {(chk == 0).mean():.3f}")
    return df.reset_index()


def ingest_1981():
    return _ingest_old(
        1981, RAW / "pnad1981" / "Dados" / "PNAD81BR.TXT", key_w=8, type_pos=25,
        hh_spec=[(11, 1), (17, 4), (26, 2), (65, 7)], p_spec=(38, 3),
        urb_codes={1, 3})


def ingest_1990():
    return _ingest_old(
        1990, RAW / "pnad1990" / "PND1990N.DAT", key_w=9, type_pos=22,
        hh_spec=[(12, 1), (18, 4), (23, 2), (57, 9)], p_spec=(35, 3),
        urb_codes={1, 3})


def _ingest_classic(year, dom_path, pes_path, dom_pos, pes_pos):
    """2001/2014 DOM+PES fixed-width pairs (positions from IBGE SAS INPUT)."""
    dcol = {k: (a - 1, a - 1 + w) for k, (a, w) in dom_pos.items()}
    dom = pd.read_fwf(dom_path, colspecs=list(dcol.values()),
                      names=list(dcol.keys()), dtype=str, encoding="latin-1")
    dom["hhid"] = dom.V0102.str.strip() + "_" + dom.V0103.str.strip()
    dom["weight"] = _num(dom.V4611)
    dom["urban"] = (_num(dom.V4105) <= 3).astype(int)
    renda = _num(dom.V4614)
    dom["welfare"] = renda.where(renda < 999999999999, np.nan)

    pcol = {k: (a - 1, a - 1 + w) for k, (a, w) in pes_pos.items()}
    kids_parts = []
    for ch in pd.read_fwf(pes_path, colspecs=list(pcol.values()),
                          names=list(pcol.keys()), dtype=str, chunksize=500_000,
                          encoding="latin-1"):
        ch["hhid"] = ch.V0102.str.strip() + "_" + ch.V0103.str.strip()
        keep = ~_num(ch.V0402).isin([6, 7, 8])         # IBGE income concept
        ch = ch[keep]
        age = _num(ch.V8005).where(lambda a: a <= 120, np.nan)
        kids_parts.append(pd.DataFrame(
            {"n_members": 1, "n_kids": (age <= 17).astype(int).to_numpy()},
            index=ch.hhid).groupby(level=0).sum())
    kids = pd.concat(kids_parts).groupby(level=0).sum()
    df = dom.set_index("hhid")[["weight", "urban", "welfare"]].join(kids, how="inner")
    return df.reset_index()


def ingest_2001():
    return _ingest_classic(
        2001, RAW / "pnad2001" / "2001" / "Dados" / "DOM2001.TXT",
        RAW / "pnad2001" / "2001" / "Dados" / "PES2001.TXT",
        dom_pos={"V0102": (5, 8), "V0103": (13, 3), "V4105": (81, 1),
                 "V4611": (142, 5), "V4614": (147, 12)},
        pes_pos={"V0102": (5, 8), "V0103": (13, 3), "V8005": (27, 3),
                 "V0402": (31, 1)})


def ingest_2014():
    return _ingest_classic(
        2014, RAW / "pnad2014" / "Dados" / "DOM2014.txt",
        RAW / "pnad2014" / "Dados" / "PES2014.txt",
        dom_pos={"V0102": (5, 8), "V0103": (13, 3), "V4105": (100, 1),
                 "V4611": (157, 5), "V4614": (162, 12)},
        pes_pos={"V0102": (5, 8), "V0103": (13, 3), "V8005": (27, 3),
                 "V0402": (31, 1)})


def ingest_2023():
    """PNADC 2023 visita 1: single person-level fixed-width file."""
    pos = {"UPA": (12, 9), "V1008": (28, 2), "V1014": (30, 2),
           "V1022": (32, 1), "V1032": (58, 15), "V2005": (92, 2),
           "V2009": (103, 3), "VD4022": (583, 8)}
    col = {k: (a - 1, a - 1 + w) for k, (a, w) in pos.items()}
    parts = []
    f = RAW / "pnadc2023" / "PNADC_2023_visita1.txt"
    for ch in pd.read_fwf(f, colspecs=list(col.values()), names=list(col.keys()),
                          dtype=str, chunksize=400_000, encoding="latin-1"):
        ch["hhid"] = (ch.UPA.str.strip() + "_" + ch.V1008.str.strip()
                      + "_" + ch.V1014.str.strip())
        ch = ch[~_num(ch.V2005).isin([17, 18, 19])]    # IBGE income concept
        age = _num(ch.V2009).where(lambda a: a <= 130, np.nan)
        inc = _num(ch.VD4022).fillna(0)
        parts.append(pd.DataFrame({
            "n_members": 1, "n_kids": (age <= 17).astype(int).to_numpy(),
            "welfare": inc.to_numpy(), "weight": _num(ch.V1032).to_numpy(),
            "urban": (_num(ch.V1022) == 1).astype(int).to_numpy()},
            index=ch.hhid).groupby(level=0).agg(
                n_members=("n_members", "sum"), n_kids=("n_kids", "sum"),
                welfare=("welfare", "sum"), weight=("weight", "first"),
                urban=("urban", "first")))
    df = pd.concat(parts).groupby(level=0).agg(
        n_members=("n_members", "sum"), n_kids=("n_kids", "sum"),
        welfare=("welfare", "sum"), weight=("weight", "first"),
        urban=("urban", "first"))
    return df.reset_index(names="hhid")


INGEST = {1981: ingest_1981, 1990: ingest_1990, 2001: ingest_2001,
          2014: ingest_2014, 2023: ingest_2023}


def finalize(df, year):
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    out = df[["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare",
              "urban"]].dropna()
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]
    pw = out.weight * out.n_members
    print(f"BRA {year}: {len(out):,} households | weighted pop {pw.sum()/1e6:.0f}M "
          f"| kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | urban "
          f"{np.average(out.urban, weights=out.weight):.2f} | mean pc income "
          f"{np.average(out.welfare/out.n_members, weights=pw):,.0f}/mo")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(INGEST)
    for year in only:
        try:
            out = finalize(INGEST[year](), year)
            out.to_parquet(CLEAN / f"hh_bra_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"BRA {year} FAILED: {e}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
