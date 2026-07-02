"""01m_roster_bra.py — person-level roster + mother assignment for Brazil.

Emits data/clean/roster_bra_{year}.parquet (one row per resident person). The
frozen household files hh_bra_*.parquet are NOT touched; this script only reads the
SAME raw files / welfare / weight / urban / kid-count conventions as
code/01_ingest_bra.py, so the roster's HOUSEHOLD AGGREGATES reproduce hh_bra_*.

Waves (runner COUNTRIES['bra']['waves']): 1981, 1990, 2001, 2014, 2023.

Welfare = household monthly income (PIP Brazil is income throughout), built exactly
as in 01_ingest_bra.py:
  1981/1990: V410 household income off the type-1 record of the mixed fixed-width
             file (all-9s = sem declaracao -> missing). Person ages from type-3.
  2001/2014: DOM V4614 household income; PES roster excludes V0402 in {6,7,8}
             (pensionista / empregado domestico / parente do empregado) per the
             IBGE income concept — the roster applies the same exclusion so the
             household member/kid counts match.
  2023:      PNADC v1 household income = sum of VD4022 over members with V2005 not
             in {17,18,19}; the roster applies the same exclusion.

Mother assignment, two ways (per 01m_roster_egy.py / 01m_roster_zaf.py):
  - EXACT : child -> the survey's own mother line-number, kept only when the mother
            is flagged alive + co-resident and the number resolves to a kept
            co-resident person. Available in 2001 and 2014 PES via V0407 (numero de
            ordem da mae), gated V0405==1 (tem mae viva = Sim) AND V0406==2 (mae
            mora no domicilio = Sim); sentinel 99 dropped. 1981/1990 PNAD and PNADC
            2023 have NO mother line-number -> exact_mother = -1 for ALL persons
            there (the EXACT chain is therefore NOT feasible; 02b runs HH + PROB).
  - PROB  : the SAME mother-id-blind heuristic as Egypt. For each child (age<=17):
            among co-resident women aged 15-64 with (woman_age - child_age) in
            [14,45], prefer the head / spouse; else the woman whose age gap is
            closest to 27; tie -> lowest line. No eligible woman -> -1 (held fixed).

Per-wave sex and relationship codes (confirmed against the embedded IBGE layout
dictionaries / value distributions):
  1981 V303 SEXO 1=homem 3=mulher (pos 26) ; V305 cond. domicilio 1=chefe 2=conjuge
       3=filho (pos 28) ; age pos 38.
  1990 V303 SEXO 1=homem 3=mulher (pos 23) ; V305 cond. domicilio 1=chefe 2=conjuge
       3=filho (pos 25) ; age pos 35.
  2001/2014 V0302 SEXO 2=Masculino 4=Feminino ; V0402 cond. familia 1=ref 2=conjuge
       3=filho ; V0301 numero de ordem (line) ; age V8005.
  2023 V2007 SEXO 1=Homem 2=Mulher ; V2005 cond. domicilio 01=responsavel
       02/03=conjuge ; V2003 numero de ordem (line) ; age V2009.

Columns: hhid, line, age, female(1/0), relate, weight, urban(1/0), hh_welfare,
is_child(age<=17), is_child14(age<=14), exact_mother(line# or -1),
prob_mother(line# or -1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bra"
CLEAN = ROOT / "data" / "clean"
GAP_LO, GAP_HI, GAP_IDEAL = 14, 45, 27   # plausible mother-child age gap


def _num(s):
    return pd.to_numeric(s, errors="coerce")


# ----------------------------------------------------------------------------- shared
def _assemble(r, pref_codes):
    """Given a frame with hhid, line, age, female, relate, weight, urban,
    hh_welfare and a possibly-set exact_mother, add is_child / is_child14 and the
    PROB heuristic, then return the canonical column order. Mirrors 01m_roster_zaf."""
    r = r.copy()
    r["age"] = _num(r.age)
    r["line"] = _num(r.line)
    r["is_child"] = (r.age <= 17).astype(int)
    r["is_child14"] = (r.age <= 14).astype(int)
    if "exact_mother" not in r.columns:
        r["exact_mother"] = -1
    r["exact_mother"] = r.exact_mother.astype("int64")

    # ---- PROB: mother-id-blind heuristic via children x co-resident women join
    kids = r[r.is_child == 1][["hhid", "line", "age"]].rename(
        columns={"line": "clin", "age": "cage"})
    women = r[(r.female == 1) & (r.age.between(15, 64))][
        ["hhid", "line", "age", "relate"]].rename(
        columns={"line": "wlin", "age": "wage"})
    women["pref"] = women.relate.isin(pref_codes).astype(int)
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
                                r.prob_mother.fillna(-1), -1).astype("int64")

    cols = ["hhid", "line", "age", "female", "relate", "weight", "urban",
            "hh_welfare", "is_child", "is_child14", "exact_mother", "prob_mother"]
    out = r[cols].dropna(
        subset=["hhid", "line", "weight", "hh_welfare"]).reset_index(drop=True)
    return out


def _exact_from_motherno(r, moth_col, present_mask, sentinels):
    """Resolve exact_mother from a within-hh mother line-number column. Keeps a
    child's value only if (present_mask), the value is a real line (>0, not a
    sentinel), and it resolves to a co-resident kept `line`."""
    pnset = r.groupby("hhid")["line"].apply(set)
    mc = _num(r[moth_col])
    cand = (present_mask & mc.notna() & (mc > 0) & ~mc.isin(sentinels)
            & r.is_child.eq(1)).to_numpy()

    def _resolves(hhid, val):
        s = pnset.get(hhid)
        return bool(s) and (int(val) in s)

    resolves = np.array([_resolves(h, v) if c else False
                         for h, v, c in zip(r.hhid, mc, cand)])
    return np.where(resolves, mc.fillna(-1), -1).astype("int64")


# ----------------------------------------------------------------- 1981 / 1990 (old)
def _build_old(year, path, key_w, type_pos, hh_spec, urb_codes,
               sex_pos, rel_pos, age_pos):
    """Mixed-record fixed-width: type-1 = household (situ, weight, npers, renda),
    type-3 = person (sex, relate, age). hhid = first key_w bytes. Reproduces the
    01_ingest_bra household income / weight / urban exactly; line = within-hh order."""
    hh_rows, p_rows = [], []
    with open(path, "rb") as fh:
        for line in fh:
            if len(line) <= type_pos:
                continue
            t = chr(line[type_pos - 1])
            key = line[:key_w].decode("ascii", "replace")
            if t == "1":
                vals = [line[a - 1:a - 1 + w].decode("ascii", "replace")
                        for a, w in hh_spec]                 # situ, weight, npers, renda
                hh_rows.append((key, *vals))
            elif t == "3":
                p_rows.append((
                    key,
                    chr(line[sex_pos - 1]),
                    chr(line[rel_pos - 1]),
                    line[age_pos - 1:age_pos - 1 + 3].decode("ascii", "replace")))
    hh = pd.DataFrame(hh_rows, columns=["hhid", "situ", "weight", "npers", "renda"])
    pp = pd.DataFrame(p_rows, columns=["hhid", "sex", "relate", "age"])

    hh["weight"] = _num(hh.weight)
    hh["urban"] = _num(hh.situ).isin(urb_codes).astype(int)
    renda = _num(hh.renda)
    nines = 10 ** hh_spec[3][1] - 1                          # all-9s = sem declaracao
    hh["hh_welfare"] = renda.where(renda != nines, np.nan)
    hh = hh[["hhid", "weight", "urban", "hh_welfare"]]

    pp["female"] = (_num(pp.sex) == 3).astype(int)           # 1=homem, 3=mulher
    pp["relate"] = _num(pp.relate)
    pp["age"] = _num(pp.age).where(lambda a: a <= 120, np.nan)
    pp["line"] = pp.groupby("hhid").cumcount() + 1           # implicit person order

    r = pp.merge(hh, on="hhid", how="inner")
    r["exact_mother"] = -1                                   # no mother line-number
    # head=1 / conjuge=2 in V305 (condicao no domicilio)
    return _assemble(r, pref_codes=[1, 2])


def build_1981():
    return _build_old(
        1981, RAW / "pnad1981" / "Dados" / "PNAD81BR.TXT", key_w=8, type_pos=25,
        hh_spec=[(11, 1), (17, 4), (26, 2), (65, 7)], urb_codes={1, 3},
        sex_pos=26, rel_pos=28, age_pos=38)


def build_1990():
    return _build_old(
        1990, RAW / "pnad1990" / "PND1990N.DAT", key_w=9, type_pos=22,
        hh_spec=[(12, 1), (18, 4), (23, 2), (57, 9)], urb_codes={1, 3},
        sex_pos=23, rel_pos=25, age_pos=35)


# ----------------------------------------------------------------- 2001 / 2014 (DOM+PES)
def _build_classic(year, dom_path, pes_path, dom_pos, pes_pos):
    """2001/2014 DOM+PES fixed-width pairs. Household income/weight/urban from DOM
    exactly as 01_ingest_bra; PES roster excludes V0402 in {6,7,8} (income concept)."""
    dcol = {k: (a - 1, a - 1 + w) for k, (a, w) in dom_pos.items()}
    dom = pd.read_fwf(dom_path, colspecs=list(dcol.values()),
                      names=list(dcol.keys()), dtype=str, encoding="latin-1")
    dom["hhid"] = dom.V0102.str.strip() + "_" + dom.V0103.str.strip()
    dom["weight"] = _num(dom.V4611)
    dom["urban"] = (_num(dom.V4105) <= 3).astype(int)
    renda = _num(dom.V4614)
    dom["hh_welfare"] = renda.where(renda < 999999999999, np.nan)
    hh = dom[["hhid", "weight", "urban", "hh_welfare"]]

    pcol = {k: (a - 1, a - 1 + w) for k, (a, w) in pes_pos.items()}
    parts = []
    for ch in pd.read_fwf(pes_path, colspecs=list(pcol.values()),
                          names=list(pcol.keys()), dtype=str, chunksize=500_000,
                          encoding="latin-1"):
        ch["hhid"] = ch.V0102.str.strip() + "_" + ch.V0103.str.strip()
        ch = ch[~_num(ch.V0402).isin([6, 7, 8])]            # IBGE income concept
        parts.append(ch)
    pp = pd.concat(parts, ignore_index=True)
    r = pd.DataFrame({
        "hhid": pp.hhid,
        "line": _num(pp.V0301),
        "age": _num(pp.V8005).where(lambda a: a <= 120, np.nan),
        "female": (_num(pp.V0302) == 4).astype(int),        # 2=Masc, 4=Fem
        "relate": _num(pp.V0402),
        "_m_alive": _num(pp.V0405),
        "_m_inhh": _num(pp.V0406),
        "_m_no": _num(pp.V0407)})
    r = r.merge(hh, on="hhid", how="inner")
    r["is_child"] = (r.age <= 17).astype(int)
    # EXACT: V0407 (mother line), gated V0405==1 (alive) & V0406==2 (in hh); 99=NA
    r["exact_mother"] = _exact_from_motherno(
        r, "_m_no", present_mask=((r._m_alive == 1) & (r._m_inhh == 2)),
        sentinels={99})
    r = r.drop(columns=["_m_alive", "_m_inhh", "_m_no"])
    return _assemble(r, pref_codes=[1, 2])                   # V0402 1=ref, 2=conjuge


def build_2001():
    return _build_classic(
        2001, RAW / "pnad2001" / "2001" / "Dados" / "DOM2001.TXT",
        RAW / "pnad2001" / "2001" / "Dados" / "PES2001.TXT",
        dom_pos={"V0102": (5, 8), "V0103": (13, 3), "V4105": (81, 1),
                 "V4611": (142, 5), "V4614": (147, 12)},
        pes_pos={"V0102": (5, 8), "V0103": (13, 3), "V0301": (16, 2),
                 "V0302": (18, 1), "V8005": (27, 3), "V0402": (31, 1),
                 "V0405": (34, 1), "V0406": (35, 1), "V0407": (36, 2)})


def build_2014():
    return _build_classic(
        2014, RAW / "pnad2014" / "Dados" / "DOM2014.txt",
        RAW / "pnad2014" / "Dados" / "PES2014.txt",
        dom_pos={"V0102": (5, 8), "V0103": (13, 3), "V4105": (100, 1),
                 "V4611": (157, 5), "V4614": (162, 12)},
        pes_pos={"V0102": (5, 8), "V0103": (13, 3), "V0301": (16, 2),
                 "V0302": (18, 1), "V8005": (27, 3), "V0402": (31, 1),
                 "V0405": (34, 1), "V0406": (35, 1), "V0407": (36, 2)})


# ----------------------------------------------------------------- 2023 (PNADC v1)
def build_2023():
    """PNADC 2023 visita 1 single person file. Household income = sum VD4022 over
    members with V2005 not in {17,18,19}; the roster applies the same exclusion.
    No mother line-number -> exact_mother = -1 for all (PROB only)."""
    pos = {"UPA": (12, 9), "V1008": (28, 2), "V1014": (30, 2),
           "V1022": (32, 1), "V1032": (58, 15), "V2003": (90, 2),
           "V2005": (92, 2), "V2007": (94, 1), "V2009": (103, 3),
           "VD4022": (583, 8)}
    col = {k: (a - 1, a - 1 + w) for k, (a, w) in pos.items()}
    # household income (sum VD4022 over kept members), weight, urban — replica of ingest
    hh_parts, p_parts = [], []
    f = RAW / "pnadc2023" / "PNADC_2023_visita1.txt"
    for ch in pd.read_fwf(f, colspecs=list(col.values()), names=list(col.keys()),
                          dtype=str, chunksize=400_000, encoding="latin-1"):
        ch["hhid"] = (ch.UPA.str.strip() + "_" + ch.V1008.str.strip()
                      + "_" + ch.V1014.str.strip())
        ch = ch[~_num(ch.V2005).isin([17, 18, 19])]         # IBGE income concept
        inc = _num(ch.VD4022).fillna(0)
        hh_parts.append(pd.DataFrame({
            "hhid": ch.hhid, "inc": inc.to_numpy(),
            "weight": _num(ch.V1032).to_numpy(),
            "urban": (_num(ch.V1022) == 1).astype(int).to_numpy()}))
        p_parts.append(ch[["hhid", "V2003", "V2005", "V2007", "V2009"]])
    hh_all = pd.concat(hh_parts, ignore_index=True)
    hh = hh_all.groupby("hhid").agg(hh_welfare=("inc", "sum"),
                                    weight=("weight", "first"),
                                    urban=("urban", "first")).reset_index()
    pp = pd.concat(p_parts, ignore_index=True)
    r = pd.DataFrame({
        "hhid": pp.hhid,
        "line": _num(pp.V2003),
        "age": _num(pp.V2009).where(lambda a: a <= 130, np.nan),
        "female": (_num(pp.V2007) == 2).astype(int),        # 1=Homem, 2=Mulher
        "relate": _num(pp.V2005)})
    r = r.merge(hh, on="hhid", how="inner")
    r["exact_mother"] = -1                                   # no mother line-number
    # 01=responsavel, 02/03=conjuge (diff/same sex)
    return _assemble(r, pref_codes=[1, 2, 3])


BUILD = {1981: build_1981, 1990: build_1990, 2001: build_2001,
         2014: build_2014, 2023: build_2023}


# ----------------------------------------------------------------------------- verify
def verify(out, year):
    """Weighted children-per-hh and weighted population from the roster vs the
    frozen hh_bra_{year}.parquet. is_child uses age<=17 to mirror the hh ingest."""
    hhp = pd.read_parquet(CLEAN / f"hh_bra_{year}.parquet")
    g = out.groupby("hhid").agg(weight=("weight", "first"),
                                n_members=("line", "size"),
                                n_kids=("is_child", "sum"))
    pop_r = float((g.weight * g.n_members).sum())
    kph_r = float(np.average(g.n_kids, weights=g.weight))
    pop_h = float((hhp.weight * hhp.n_members).sum())
    kph_h = float(np.average(hhp.n_kids, weights=hhp.weight))
    nk = int(out.is_child.sum())
    exok = "n/a"
    if nk:
        ex = int((out.is_child.eq(1) & (out.exact_mother > 0)).sum())
        pr = int((out.is_child.eq(1) & (out.prob_mother > 0)).sum())
        exok = f"EXACT {ex/nk*100:4.1f}% | PROB {pr/nk*100:4.1f}%"
    dp = (pop_r / pop_h - 1) * 100
    dk = (kph_r / kph_h - 1) * 100
    flag = "" if (abs(dp) < 1 and abs(dk) < 1) else "  <-- CHECK >1%"
    print(f"{year}: hh={len(g):>7,} | pop roster {pop_r/1e6:6.2f}M vs hh "
          f"{pop_h/1e6:6.2f}M ({dp:+.2f}%) | kids/hh roster {kph_r:.3f} vs hh "
          f"{kph_h:.3f} ({dk:+.2f}%) | {exok}{flag}")
    return abs(dp) < 1 and abs(dk) < 1


def main():
    CLEAN.mkdir(exist_ok=True)
    only = [int(a) for a in sys.argv[1:]] or list(BUILD)
    for year in only:
        out = BUILD[year]()
        out.to_parquet(CLEAN / f"roster_bra_{year}.parquet")
        verify(out, year)
    print("done -> data/clean/roster_bra_*.parquet")


if __name__ == "__main__":
    main()
