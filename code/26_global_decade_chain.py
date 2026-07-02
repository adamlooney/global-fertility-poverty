"""26_global_decade_chain.py — worldwide $3 fertility decomposition, DECADE-CHAINED,
1981->2019, from ACTUAL DATA ONLY (no synthetic/model cells).

Numerator (people lifted by the fertility decline), per country, summed over its
CONSECUTIVE-wave mother-level transport margins (short links -> avoids the Vogl 40-yr
reversal), each bucketed to the decade of its midpoint; PLUS, for the two giants whose
microdata starts after 1981 (China, Indonesia), the 1981-1990 decade from IPUMS census
fertility imposed on the earliest micro welfare anchor (Phase C, validated-reliable only).
All margins are the real rank-preserving transport (02b/02c), method PROB (mother level).

Denominator = official PIP global $3 decline per decade (lined-up, counts of people).
Countries with no usable microdata contribute 0 to the numerator -> the worldwide share
is a COVERAGE-STATED LOWER BOUND. We also report the within-covered-sample share and the
coverage (covered official decline / global official decline).

Outputs: out/global_decade_actual.csv + printed per-decade table and the headline.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
def _load(name, path):
    s = _ilu.spec_from_file_location(name, str(_here / path))
    m = _ilu.module_from_spec(s); s.loader.exec_module(m); return m
M = _load("m02b", "02b_transport_mother.py")     # decompose_pair, hh_anchored, ...
C = _load("m02c", "02c_transport_anchor.py")     # decompose_anchor, census_marginal
RUN = M.RUN
AG = _load("ag", "05_aggregate.py")              # _linedup

import sys
ROOT = _here.parent
OUT = ROOT / "out"
CLEAN = ROOT / "data" / "clean"
EXT = ROOT / "data" / "external" / "pip"
LINE = float(sys.argv[1]) if len(sys.argv) > 1 else 3.00
LDFILE = {3.00: "pip_300_linedup_2026-06-10.csv",
          4.20: "pip_420_linedup_2026-06-10.csv",
          8.30: "pip_830_linedup_2026-06-10.csv"}[round(LINE, 2)]
SEED = 12345
NODES = [1981, 1990, 2000, 2010, 2019]
DECADES = list(zip(NODES[:-1], NODES[1:]))
# the only countries where a CENSUS-based 1981-1990 decade is both needed (micro starts
# after 1981) and validated reliable (Phase C interior gap small): China, Indonesia.
CENSUS_80s = {"chn": (1988, 1982, 1990), "idn": (1993, 1980, 1990)}  # anchor, censusB0, censusB1


def decade_of(y):
    for t0, t1 in DECADES:
        if t0 <= y <= t1:
            return f"{t0}-{t1}"
    return None


_LD = None
def _linedup():
    """lined-up PIP at the chosen LINE (annual, all countries)."""
    global _LD
    if _LD is None:
        d = pd.read_csv(EXT / LDFILE)
        d = d[d.reporting_level == "national"]
        d = d.sort_values("welfare_type").drop_duplicates(
            ["country_code", "reporting_year"], keep="first")
        _LD = d
    return _LD


def pop_at(code, year):
    d = _linedup()
    s = d[d.country_code == code]
    if s.empty:
        return np.nan
    i = (s.reporting_year - year).abs().idxmin()
    return float(s.loc[i, "reporting_pop"])


def official_decline_by_decade():
    """global + per-country official decline (counts) per decade, from lined-up PIP."""
    d = _linedup()
    node = {}
    for t in NODES:
        s = d.copy(); s["dd"] = (s.reporting_year - t).abs()
        s = s.sort_values("dd").drop_duplicates("country_code", keep="first")
        node[t] = s.set_index("country_code").apply(
            lambda r: r.headcount * r.reporting_pop, axis=1)
    glob, percc = {}, {}
    for t0, t1 in DECADES:
        common = node[t0].index.union(node[t1].index)
        a = node[t0].reindex(common).fillna(0); b = node[t1].reindex(common).fillna(0)
        percc[f"{t0}-{t1}"] = (a - b)               # per-country decline this decade
        glob[f"{t0}-{t1}"] = float((a - b).sum())
    return glob, percc


def micro_pair_margin(iso, a, b):
    """real mother-level (PROB) symmetric fertility margin for a consecutive wave pair."""
    rng = np.random.default_rng(SEED)
    d = M.decompose_pair(iso, a, b, LINE, "PROB", rng)
    return d["d_all"]


def census_80s_margin(iso):
    """1981-1990 fertility margin from IPUMS census fertility on the earliest micro anchor:
    H(anchor; censusB0 fert) - H(anchor; censusB1 fert)."""
    anchor, B0, B1 = CENSUS_80s[iso]
    h0 = C.decompose_anchor(iso, anchor, B0, LINE, "PROB")["H_cf"]
    h1 = C.decompose_anchor(iso, anchor, B1, LINE, "PROB")["H_cf"]
    return h0 - h1, 0.5 * (pop_at(RUN.COUNTRIES[iso]["pip"], 1981)
                           + pop_at(RUN.COUNTRIES[iso]["pip"], 1990))


def main():
    glob_decl, perc_decl = official_decline_by_decade()
    num = {f"{a}-{b}": 0.0 for a, b in DECADES}        # people lifted, actual data
    covered_codes = {k: set() for k in num}            # which countries contribute each decade
    rows = []

    for iso, cfg in RUN.COUNTRIES.items():
        code = cfg["pip"]
        waves = sorted(cfg["waves"])
        # consecutive-wave mother transports (short links), bucketed by midpoint decade
        for a, b in zip(waves[:-1], waves[1:]):
            dec = decade_of((a + b) / 2)
            if dec is None:
                continue
            if not all((CLEAN / f"roster_{iso}_{y}.parquet").exists() for y in (a, b)):
                continue                                # no roster -> can't do mother transport
            try:
                m = micro_pair_margin(iso, a, b)
            except Exception as e:
                print(f"  skip {iso} {a}-{b}: {e}")
                continue
            pm = 0.5 * (pop_at(code, a) + pop_at(code, b))
            lifted = m * pm
            num[dec] += lifted; covered_codes[dec].add(code)
            rows.append(dict(iso=iso, decade=dec, kind="micro", pair=f"{a}-{b}",
                             margin_pp=m * 100, pop_mid=pm, lifted=lifted))
        # census-based 1981-1990 for the giants whose micro starts after 1981
        if iso in CENSUS_80s:
            m, pm = census_80s_margin(iso)
            lifted = m * pm
            num["1981-1990"] += lifted; covered_codes["1981-1990"].add(code)
            rows.append(dict(iso=iso, decade="1981-1990", kind="census",
                             pair=f"{CENSUS_80s[iso][1]}-{CENSUS_80s[iso][2]}",
                             margin_pp=m * 100, pop_mid=pm, lifted=lifted))

    pd.DataFrame(rows).to_csv(OUT / f"global_decade_actual_{LINE:.2f}.csv", index=False)

    print(f"=== ACTUAL-DATA decade-chained worldwide, ${LINE:.2f}/day, 1981->2019 ===")
    print(f"{'decade':10} {'official decl':>14} {'covered decl':>14} {'fertility':>12} "
          f"{'share(cov)':>10} {'cover%':>7}")
    tot_decl = tot_num = tot_cov = 0.0
    for a, b in DECADES:
        k = f"{a}-{b}"
        decl = glob_decl[k]
        cov = float(perc_decl[k].reindex(list(covered_codes[k])).fillna(0).sum())
        fert = num[k]
        tot_decl += decl; tot_num += fert; tot_cov += cov
        sh = fert / cov * 100 if abs(cov) > 1e-9 else float("nan")
        print(f"{k:10} {decl/1e6:11,.0f}M {cov/1e6:11,.0f}M {fert/1e6:9,.0f}M "
              f"{sh:8.0f}% {cov/decl*100 if decl else float('nan'):6.0f}%")
    print("-" * 72)
    print(f"{'1981-2019':10} {tot_decl/1e6:11,.0f}M {tot_cov/1e6:11,.0f}M {tot_num/1e6:9,.0f}M "
          f"{tot_num/tot_cov*100:8.1f}% {tot_cov/tot_decl*100:6.0f}%")
    print(f"\nfertility share of the OFFICIAL global decline (lower bound, uncovered=0): "
          f"{tot_num/tot_decl*100:.1f}%")
    print(f"fertility share within the COVERED sample ({tot_cov/tot_decl*100:.0f}% of the "
          f"global decline): {tot_num/tot_cov*100:.1f}%")
    # 1990-2019 sub-window (validation vs the existing ~14% mother-level worldwide)
    d90 = sum(glob_decl[f"{a}-{b}"] for a, b in DECADES if a >= 1990)
    n90 = sum(num[f"{a}-{b}"] for a, b in DECADES if a >= 1990)
    c90 = sum(float(perc_decl[f"{a}-{b}"].reindex(list(covered_codes[f"{a}-{b}"])).fillna(0).sum())
              for a, b in DECADES if a >= 1990)
    print(f"\n1990-2019 sub-window: fertility {n90/1e6:,.0f}M / covered {c90/1e6:,.0f}M "
          f"= {n90/c90*100:.1f}% (cf. existing mother-level worldwide ~14%)")
    print(f"saved out/global_decade_actual_{LINE:.2f}.csv")


if __name__ == "__main__":
    main()
