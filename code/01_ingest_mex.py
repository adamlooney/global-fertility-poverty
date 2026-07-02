"""01_ingest_mex.py — Mexico ENIGH -> harmonized household tables.

CSV waves (pilot): 2008 (NCV concil-2010), 2016, 2024 (nueva serie).
DBF waves (tradicional, added 2026-06-12 per coverage clock — 9.6pp of the
under-18-share decline was pre-2008): 1984, 1989, 2000.
  All three: FOLIO unique in concen AND hogares (single household per
  dwelling in these files); welfare = INGCOR (quarterly current income,
  same concept as ing_cor later); size = TOT_RESI (matches roster count
  ~97%, same convention as 2008); weight = FACTOR from hogares.dbf.
  Urban: 1984/89 ZONA=='1' (alta densidad; 65% of hh, matches ~66% urban);
  2000 ESTRATO<=3 in concen (4 = rural <2,500; 22.8% of hh — 2008 semantics).
  EDAD clean 0-97, no sentinel codes.

Welfare concept: INCOME (ing_cor/INGCOR, quarterly household current income) —
matches PIP Mexico (welfare_type=income, anchors every wave 1984-2024).
Kids = persons aged 0-17 in poblacion roster.

Output: data/clean/hh_mex_{year}.parquet  (hhid, weight, n_kids, n_adults, n_members,
welfare, urban) + validation prints (roster vs size; weighted population).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dbfread import DBF

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mex"
CLEAN = ROOT / "data" / "clean"

DBF_WAVES = {
    1984: {
        "concen": "enigh1984/concen_dbf/CONCE84.dbf",
        "poblacion": "enigh1984/poblacion_dbf/POBLA84.dbf",
        "hogares": "enigh1984/hogares_dbf/hogares.dbf",
        "urban": ("hogares", "ZONA", lambda z: z == 1),
    },
    1989: {
        "concen": "enigh1989/concen_dbf/CONCE89.dbf",
        "poblacion": "enigh1989/poblacion_dbf/POBLA89.dbf",
        "hogares": "enigh1989/hogares_dbf/hogares.dbf",
        "urban": ("hogares", "ZONA", lambda z: z == 1),
    },
    2000: {
        "concen": "enigh2000/concen_dbf/concen.dbf",
        "poblacion": "enigh2000/poblacion_dbf/pobla.dbf",
        "hogares": "enigh2000/hogares_dbf/hogares.dbf",
        "urban": ("concen", "ESTRATO", lambda z: z <= 3),
    },
}

WAVES = {
    2008: {
        # NCV (concil-2010) naming: ingcor/tot_resi; urban from hogares.estrato
        # (1=100k+, 2=15k-100k, 3=2.5k-15k, 4=rural<2.5k -- tam_loc semantics)
        "concentrado": "enigh2008/concentrado/concentrado.csv",
        "poblacion": "enigh2008/poblacion/poblacion.csv",
        "hogares_urban": "enigh2008/hogares/hogares.csv",
        "income": "ingcor", "size": "tot_resi", "weight": "factor",
        "edad": "edad", "tam_loc": "estrato",
    },
    2016: {
        "concentrado": "enigh2016/concentradohogar/concentradohogar.csv",
        "poblacion": "enigh2016/poblacion/poblacion.csv",
        "income": "ing_cor", "size": "tot_integ", "weight": "factor",
        "edad": "edad", "tam_loc": "tam_loc",
    },
    2024: {
        "concentrado": "enigh2024/concentradohogar/concentradohogar.csv",
        "poblacion": "enigh2024/poblacion/poblacion.csv",
        "income": "ing_cor", "size": "tot_integ", "weight": "factor",
        "edad": "edad", "tam_loc": "tam_loc",
    },
}


def find_file(rel: str) -> Path:
    """Resolve a wave file, tolerating renamed CSVs inside the same folder."""
    p = RAW / rel
    if p.exists():
        return p
    folder = p.parent
    hits = list(folder.glob("*.csv")) if folder.exists() else []
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"{rel} (folder has: {[h.name for h in hits][:5]})")


def ingest(year: int, cfg: dict) -> pd.DataFrame:
    con = pd.read_csv(find_file(cfg["concentrado"]), low_memory=False)
    pob = pd.read_csv(find_file(cfg["poblacion"]), low_memory=False)
    con.columns = [c.lower().strip() for c in con.columns]
    pob.columns = [c.lower().strip() for c in pob.columns]
    keys = ["folioviv", "foliohog"]
    if "hogares_urban" in cfg:
        # urban indicator lives in the hogares table for this wave
        hog = pd.read_csv(find_file(cfg["hogares_urban"]), low_memory=False)
        hog.columns = [c.lower().strip() for c in hog.columns]
        con = con.drop(columns=[cfg["tam_loc"]], errors="ignore").merge(
            hog[keys + [cfg["tam_loc"]]], on=keys, how="left", validate="1:1")
    # children 0-17 per household from the roster
    _edad = pd.to_numeric(pob[cfg["edad"]], errors="coerce")
    pob["_kid"] = (_edad <= 17).astype(int)
    pob["_kid14"] = (_edad <= 14).astype(int)
    kids = pob.groupby(keys).agg(n_kids=("_kid", "sum"), n_roster=("_kid", "count"),
                                 n_kids_0_14=("_kid14", "sum")).reset_index()
    df = con.merge(kids, on=keys, how="left", validate="1:1")
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_members"] = pd.to_numeric(df[cfg["size"]], errors="coerce")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["weight"] = pd.to_numeric(df[cfg["weight"]], errors="coerce")
    df["welfare"] = pd.to_numeric(df[cfg["income"]], errors="coerce")
    df["urban"] = (pd.to_numeric(df[cfg["tam_loc"]], errors="coerce") <= 3).astype(int)
    df["hhid"] = df.folioviv.astype(str) + "_" + df.foliohog.astype(str)
    _b7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]
    out = df[_b7 + [c for c in ["n_kids_0_14"] if c in df]].dropna(subset=_b7)
    out = out[(out.weight > 0) & (out.n_members > 0)]

    # validation
    rd = (df.n_roster - df.n_members).abs()
    pop = (out.weight * out.n_members).sum() / 1e6
    print(f"MEX {year}: {len(out):,} households | weighted pop {pop:.1f}M | "
          f"kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | "
          f"hh size {np.average(out.n_members, weights=out.weight):.2f} | "
          f"urban {np.average(out.urban, weights=out.weight):.2f} | "
          f"roster-vs-tot_integ mismatch>0: {(rd > 0).mean():.1%}")
    return out


def _dbf(rel: str, cols: list[str]) -> pd.DataFrame:
    t = DBF(RAW / rel, char_decode_errors="replace")
    return pd.DataFrame([{c: r[c] for c in cols} for r in t])


def ingest_dbf(year: int, cfg: dict) -> pd.DataFrame:
    usrc, uvar, ufun = cfg["urban"]
    con = _dbf(cfg["concen"],
               ["FOLIO", "INGCOR", "TOT_RESI"] + ([uvar] if usrc == "concen" else []))
    hog = _dbf(cfg["hogares"],
               ["FOLIO", "FACTOR"] + ([uvar] if usrc == "hogares" else []))
    pob = _dbf(cfg["poblacion"], ["FOLIO", "EDAD"])

    _edad = pd.to_numeric(pob.EDAD, errors="coerce")
    kid = (_edad <= 17).astype(int)
    kid14 = (_edad <= 14).astype(int)
    g = pd.DataFrame({"_k": kid.to_numpy(), "_k14": kid14.to_numpy(), "_o": 1},
                     index=pob.FOLIO.astype(str)).groupby(level=0)
    kids = pd.DataFrame({"n_kids": g._k.sum(), "n_roster": g._o.size(),
                         "n_kids_0_14": g._k14.sum()})

    df = (con.assign(FOLIO=con.FOLIO.astype(str))
          .merge(hog.assign(FOLIO=hog.FOLIO.astype(str)),
                 on="FOLIO", how="inner", validate="1:1")
          .set_index("FOLIO").join(kids, how="left"))
    df["n_kids"] = df.n_kids.fillna(0).astype(int)
    df["n_kids_0_14"] = df.n_kids_0_14.fillna(0).astype(int)
    df["n_members"] = pd.to_numeric(df.TOT_RESI, errors="coerce")
    df["n_adults"] = (df.n_members - df.n_kids).clip(lower=0)
    df["weight"] = pd.to_numeric(df.FACTOR, errors="coerce")
    df["welfare"] = pd.to_numeric(df.INGCOR, errors="coerce")
    df["urban"] = ufun(pd.to_numeric(df[uvar], errors="coerce")).astype(int)
    df = df.reset_index(names="hhid")
    _b7 = ["hhid", "weight", "n_kids", "n_adults", "n_members", "welfare", "urban"]
    out = df[_b7 + [c for c in ["n_kids_0_14"] if c in df]].dropna(subset=_b7)
    out = out[(out.weight > 0) & (out.n_members > 0) & (out.welfare >= 0)]

    rd = (df.n_roster - df.n_members).abs()
    pop = (out.weight * out.n_members).sum() / 1e6
    print(f"MEX {year}: {len(out):,} households | weighted pop {pop:.1f}M | "
          f"kids/hh {np.average(out.n_kids, weights=out.weight):.2f} | "
          f"hh size {np.average(out.n_members, weights=out.weight):.2f} | "
          f"urban {np.average(out.urban, weights=out.weight):.2f} | "
          f"roster-vs-tot_resi mismatch>0: {(rd > 0).mean():.1%}")
    return out


def main() -> None:
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or None
    for year, cfg in {**DBF_WAVES, **WAVES}.items():
        if only and year not in only:
            continue
        try:
            out = ingest_dbf(year, cfg) if year in DBF_WAVES else ingest(year, cfg)
            out.to_parquet(CLEAN / f"hh_mex_{year}.parquet", index=False)
        except Exception as e:  # noqa: BLE001
            print(f"MEX {year} FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
