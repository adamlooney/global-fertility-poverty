"""02b_transport_mother.py — mother-level rank-preserving transport (all countries).

Only the GENERATION of the counterfactual household kid count changes vs the household
engine; everything downstream (n_cf = n_adults + m_cf, per-capita recompute, the
headcount objects) is identical, so HH / EXACT / PROB are apples-to-apples.

  HH    — household is the unit (replica of 02_transport; validated to match the engine).
  EXACT — mother is the unit, children via the survey's mother line-number
          (roster.exact_mother). Run only where ALL chained waves have it.
  PROB  — mother is the unit, children via the mother-id-blind heuristic
          (roster.prob_mother). The workhorse (available ~every wave); validated vs
          EXACT where both exist (child->mother agreement).

Reaggregation: cf household kids = Σ cf per-mother kids + children not linked to a
co-resident mother (held fixed). Per-wave PIP anchored; symmetric fwd/bwd; chained;
seed 12345. Reads data/clean/roster_{iso}_{year}.parquet + hh_{iso}_{year}.parquet.

Usage: python code/02b_transport_mother.py {iso}   (writes out/mother_compare_{iso}.csv)
"""
import importlib.util as _ilu
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

_here = Path(__file__).resolve().parent
_t = _ilu.spec_from_file_location("transport", str(_here / "02_transport.py"))
T = _ilu.module_from_spec(_t); _t.loader.exec_module(T)
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
RUN = _ilu.module_from_spec(_r); _r.loader.exec_module(RUN)

ROOT = _here.parent
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "out"
PIP = ROOT / "data" / "external" / "pip"
LF = {3.00: "pip_300_surveyonly_2026-06-10.csv",
      4.20: "pip_420_surveyonly_2026-06-10.csv",
      8.30: "pip_830_surveyonly_2026-06-10.csv"}
SEED = 12345


def waves_of(iso):
    return list(RUN.COUNTRIES[iso]["waves"])


def pipcode(iso):
    return RUN.COUNTRIES[iso]["pip"]


def welfare_concept(iso):
    wt = RUN.COUNTRIES[iso].get("welfare_type", "consumption")
    return "income" if str(wt).startswith("income") else "consumption"


def pip_hc(iso, line, year):
    d = pd.read_csv(PIP / LF[line])
    wt = welfare_concept(iso)
    s = d[(d.country_code == pipcode(iso)) & (d.reporting_level == "national")
          & (d.welfare_type == wt)]
    if len(s) == 0:                                   # fall back to any concept
        s = d[(d.country_code == pipcode(iso)) & (d.reporting_level == "national")]
    return float(s.loc[(s.reporting_year - year).abs().idxmin(), "headcount"])


def hh_anchored(iso, year, line, es=None):
    hh = pd.read_parquet(CLEAN / f"hh_{iso}_{year}.parquet").copy()
    hh["hhid"] = hh["hhid"].astype(str)        # normalize id dtype (some built waves
    cfg = RUN.COUNTRIES[iso]                    # store hhid as int, others as string)
    # by_cell countries (China: CHIP rural/urban are separate self-weighted samples)
    # must be anchored rural/urban SEPARATELY to PIP's rural/urban headcounts and
    # population-weighted -- exactly as the frozen runner does. A single national
    # anchor mis-weights the rural/urban mix and distorts the near-line density the
    # transport moves. anchor_by_cell reads PIP at $3.00 only, so by_cell applies at
    # the benchmark line; $4.20 falls back to national (flagged, not the headline).
    # es (equivalence scale, for the scale-robustness path) changes the welfare
    # divisor at anchoring AND in _res_full; by_cell + es is not used together.
    if cfg.get("by_cell") and abs(line - 3.00) < 1e-9 and es is None:
        hh = RUN.anchor_by_cell(hh, cfg, year, line, quiet=True)
    else:
        hh, _ = T.pip_anchor(hh, pip_hc(iso, line, year), line, es=es)
    return hh.reset_index(drop=True)


def mother_frame(iso, year, method, hh):
    """Mother (or household) frame for the CDF. Weights + urban come from the
    ANCHORED hh frame (so by_cell population weights propagate to China); identical
    to the roster's own for every other country."""
    r = pd.read_parquet(CLEAN / f"roster_{iso}_{year}.parquet")
    r["hhid"] = r["hhid"].astype(str)          # match hh_anchored's hhid dtype
    # welfare_pc (anchored household per-capita) rides along so the tie-break
    # bounds (welfare_asc/desc) can order equal-kids mothers by household welfare.
    wmap = hh[["hhid", "weight", "urban", "welfare_pc"]].drop_duplicates("hhid")
    hhu = r.groupby("hhid").agg(n_kids=("is_child", "sum")).reset_index().merge(
        wmap, on="hhid", how="inner")
    if method == "HH":
        m = hhu.rename(columns={"n_kids": "n_kids_mother"})
        return (m[["hhid", "urban", "weight", "welfare_pc", "n_kids_mother"]],
                pd.Series(0, index=hhu.hhid))
    col = "exact_mother" if method == "EXACT" else "prob_mother"
    kids = r[(r.is_child == 1) & (r[col] > 0)]
    g = kids.groupby(["hhid", col]).size().rename("n_kids_mother").reset_index()
    g = g.merge(wmap, on="hhid", how="inner")
    # mother's own age (for the demographic 'age' tie-break): roster row (hhid, line)
    ages = r[["hhid", "line", "age"]].rename(columns={"line": col, "age": "m_age"})
    g = g.merge(ages, on=["hhid", col], how="left")
    g["m_age"] = g.m_age.fillna(g.m_age.median())
    linked = g.groupby("hhid")["n_kids_mother"].sum()
    unl = (hhu.set_index("hhid").n_kids - linked.reindex(hhu.hhid).fillna(0)).clip(lower=0)
    return g[["hhid", "urban", "weight", "welfare_pc", "n_kids_mother", "m_age"]], unl


def _cf_counts(m0, m1, rng, tiebreaker="random"):
    # HH-only source wave (no linked mothers, e.g. KEN 1992 corrupted roster):
    # nothing to transport -> caller holds every child fixed via unl0. Returning the
    # empty frame (with a cf column) is the mathematically identical "hold-fixed"
    # result and is inert for every wave that DOES have linked mothers.
    # tiebreaker: 'random' (seeded; the headline), 'welfare_asc'/'welfare_desc'
    # (order equal-kids mothers by household welfare -> the Manski-style tie-break
    # bounds, mirroring 02_transport._latent_rank), 'gauss' (Gaussian-copula:
    # within ties the latent = rho_hat*z_welfare + sqrt(1-rho_hat^2)*noise, with
    # rho_hat the cell's own normal-scores welfare-children correlation, so the
    # assignment mirrors the observed welfare-fertility dependence; rho_hat=0
    # reproduces 'random', rho_hat=-1 'welfare_desc'), or 'age' (deterministic
    # demographic ordering: younger mothers -- whose fertility is least
    # complete -- receive the higher counterfactual counts).
    if len(m0) == 0:
        return m0.assign(cf=pd.Series(dtype=float))

    def _nscore(x):
        r_ = pd.Series(x).rank(method="average").to_numpy()
        return ndtri((r_ - 0.5) / len(r_))

    out = []
    for cell, g0 in m0.groupby("urban"):
        g1 = m1[m1.urban == cell]
        if len(g1) == 0:
            out.append(g0.assign(cf=g0.n_kids_mother)); continue
        if tiebreaker == "welfare_asc":
            tie = g0.welfare_pc.to_numpy()
        elif tiebreaker == "welfare_desc":
            tie = -g0.welfare_pc.to_numpy()
        elif tiebreaker == "gauss":
            zw = _nscore(g0.welfare_pc.to_numpy())
            zk = _nscore(g0.n_kids_mother.to_numpy())
            rho = float(np.corrcoef(zw, zk)[0, 1]) if len(g0) >= 30 else 0.0
            if not np.isfinite(rho):
                rho = 0.0
            tie = rho * zw + np.sqrt(1 - rho ** 2) * rng.standard_normal(len(g0))
        elif tiebreaker == "age":
            if "m_age" not in g0.columns:
                raise ValueError("'age' tiebreaker needs the mother frame (m_age)")
            tie = -g0.m_age.to_numpy()   # oldest first -> fewest counterfactual kids
        else:
            tie = rng.random(len(g0))
        g0 = g0.assign(_tie=tie).sort_values(["n_kids_mother", "_tie"])
        w = g0.weight.to_numpy()
        latent = np.cumsum(w) / w.sum()
        t = g1.groupby("n_kids_mother").weight.sum().sort_index()
        ks, cdf = t.index.to_numpy(), (t.cumsum() / t.sum()).to_numpy()
        idx = np.clip(np.searchsorted(cdf, latent, side="left"), 0, len(ks) - 1)
        out.append(g0.assign(cf=ks[idx]).drop(columns="_tie"))
    return pd.concat(out)


def _res(hh, m_cf, line):
    n_cf = (hh.n_adults + m_cf).to_numpy()
    wpc_cf = np.where(n_cf > 0, hh.welfare_pc.to_numpy() * hh.n_members.to_numpy()
                      / np.where(n_cf > 0, n_cf, 1), np.inf)
    w, nm, k0 = hh.weight.to_numpy(), hh.n_members.to_numpy(), hh.n_kids.to_numpy()
    pc0 = hh.welfare_pc.to_numpy()
    poor0, poorcf, hk = pc0 < line, wpc_cf < line, k0 > 0
    def strat(wpc, npers):
        sel = w * npers * hk
        return float((sel * (np.asarray(wpc) < line)).sum() / max(sel.sum(), 1e-9))
    return dict(
        H_base=T.person_headcount(hh.welfare_pc, hh.weight, hh.n_members, line),
        H_cf=T.person_headcount(wpc_cf, hh.weight, pd.Series(n_cf), line),
        child_base=float((w * k0 * poor0).sum() / max((w * k0).sum(), 1e-9)),
        child_denom=float((w * k0 * poorcf).sum() / max((w * k0).sum(), 1e-9)),
        H_base_wk=strat(pc0, nm), H_cf_wk=strat(wpc_cf, n_cf))


def _cf_household_kids(hh0, m0, m1, unl0, rng, tiebreaker="random"):
    """Counterfactual household kid count from the mother transport: cf per-mother
    kids summed to the household + unlinked kids held fixed, aligned to hh0."""
    cf = _cf_counts(m0, m1, rng, tiebreaker)
    hh_mcf = cf.groupby("hhid")["cf"].sum()
    idx = hh0.hhid
    return (hh_mcf.reindex(idx).fillna(0).to_numpy()
            + unl0.reindex(idx).fillna(0).to_numpy())


def leg(hh0, m0, m1, unl0, line, rng, tiebreaker="random"):
    m_cf = _cf_household_kids(hh0, m0, m1, unl0, rng, tiebreaker)
    return _res(hh0, pd.Series(m_cf, index=hh0.index), line)


def _res_full(hh, m_cf, line, hold_childless=True):
    """Full FORWARD-leg object set given a counterfactual household kid count m_cf
    (from the mother transport). Mirrors 02_transport.transport_pair's objects EXACTLY
    so 08_xyz / 09_extint consume the mother engine with identical dict keys. Per-capita
    (the $/day metric). Childless held fixed by default (the child-centered forward
    object: Y>=Z and zero childless leakage)."""
    a = hh.n_adults.to_numpy(float); k0 = hh.n_kids.to_numpy(float)
    w = hh.weight.to_numpy(float); nm = hh.n_members.to_numpy(float)
    pc0 = hh.welfare_pc.to_numpy(float); W = pc0 * nm          # scaled total welfare
    kcf = np.asarray(m_cf, float)
    if hold_childless:
        kcf = np.where(k0 == 0, 0.0, kcf)
    n_cf = a + kcf
    wpc_cf = np.divide(W, n_cf, out=np.full(W.shape, np.inf), where=n_cf > 0)
    poor0, poorcf, hk = pc0 < line, wpc_cf < line, k0 > 0

    def strat(wpc, npers, mask):
        sel = w * npers * mask
        den = sel.sum()
        return float((sel * (np.asarray(wpc) < line)).sum() / den) if den > 0 else np.nan

    res = dict(
        H_base=float((w * nm * poor0).sum() / (w * nm).sum()),
        H_cf=float((w * n_cf * poorcf).sum() / max((w * n_cf).sum(), 1e-9)),
        H_base_wk=strat(pc0, nm, hk), H_cf_wk=strat(wpc_cf, n_cf, hk),
        H_base_wok=strat(pc0, nm, ~hk), H_cf_wok=strat(wpc_cf, n_cf, ~hk),
        child_base=float((w * k0 * poor0).sum() / max((w * k0).sum(), 1e-9)),
        child_cf=float((w * kcf * poorcf).sum() / max((w * kcf).sum(), 1e-9)),
        child_denom=float((w * k0 * poorcf).sum() / max((w * k0).sum(), 1e-9)),
        child_comp=float((w * kcf * poor0).sum() / max((w * kcf).sum(), 1e-9)))
    # extensive (0<->1) vs intensive (count|>=1) via the order-invariant intermediate
    k_int = np.where((kcf == 0) & (k0 >= 1), 1.0, kcf)
    n_int = a + k_int
    wpc_int = np.divide(W, n_int, out=np.full(W.shape, np.inf), where=n_int > 0)
    H_int = float((w * n_int * (wpc_int < line)).sum() / (w * n_int).sum())
    res["H_int"] = H_int
    res["d_intensive"] = res["H_base"] - H_int
    res["d_extensive"] = H_int - res["H_cf"]
    return res


def transport_pair_m(iso, y0, y1, line, method="PROB", rng=None, hold_childless=True):
    """Mother-level FORWARD-leg transport (impose y1's children-per-mother distribution
    on y0), returning the full object dict of _res_full — the mother analog of
    02_transport.transport_pair(df0=y0, df1=y1, margin='kids', hold_childless=...)."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    hh0 = hh_anchored(iso, y0, line)
    m0, u0 = mother_frame(iso, y0, method, hh0)
    m1, _ = mother_frame(iso, y1, method, hh_anchored(iso, y1, line))
    m_cf = _cf_household_kids(hh0, m0, m1, u0, rng)
    return _res_full(hh0, m_cf, line, hold_childless)


def decompose_pair(iso, y0, y1, line, method, rng, es=None, tiebreaker="random"):
    hh0, hh1 = hh_anchored(iso, y0, line, es), hh_anchored(iso, y1, line, es)
    m0, u0 = mother_frame(iso, y0, method, hh0)
    m1, u1 = mother_frame(iso, y1, method, hh1)
    f = leg(hh0, m0, m1, u0, line, rng, tiebreaker)
    r = leg(hh1, m1, m0, u1, line, rng, tiebreaker)
    return dict(decline=f["H_base"] - r["H_base"],
                d_all=0.5 * ((f["H_base"] - f["H_cf"]) + (r["H_cf"] - r["H_base"])),
                d_fwd=f["H_base"] - f["H_cf"], d_rev=r["H_cf"] - r["H_base"],
                d_child=f["child_base"] - f["child_denom"],
                child_decl=f["child_base"] - r["child_base"],
                d_wk=f["H_base_wk"] - f["H_cf_wk"],
                wk_decl=f["H_base_wk"] - r["H_base_wk"],
                H0=f["H_base"], H1=r["H_base"],
                child_H0=f["child_base"], child_H1=r["child_base"])


def sym_bounds_m(iso, y0, y1, line, method="PROB"):
    """Tie-break (Manski-style) bounds on the mother-level symmetric all-person
    margin, paired coherently across legs exactly as 02_transport.sym_bounds:
    welfare_asc maximizes the forward (kids-removal) leg but minimizes the reverse,
    so the random-tiebreaker d_all lies inside [d_sym_lo, d_sym_hi] by construction."""
    hh0, hh1 = hh_anchored(iso, y0, line), hh_anchored(iso, y1, line)
    m0, u0 = mother_frame(iso, y0, method, hh0)
    m1, u1 = mother_frame(iso, y1, method, hh1)
    d_fwd, d_rev = [], []
    for tb in ("welfare_asc", "welfare_desc"):
        rng = np.random.default_rng(SEED)          # unused for asc/desc; determinism
        f = leg(hh0, m0, m1, u0, line, rng, tb)
        r = leg(hh1, m1, m0, u1, line, rng, tb)
        d_fwd.append(f["H_base"] - f["H_cf"])
        d_rev.append(r["H_cf"] - r["H_base"])
    return {"d_sym_lo": 0.5 * (min(d_fwd) + min(d_rev)),
            "d_sym_hi": 0.5 * (max(d_fwd) + max(d_rev))}


def dr_pair(iso, y0, y1, line):
    """Datt-Ravallion growth/redistribution on the anchored wave pair. DR is
    transport-free (rescales each wave's welfare to the other's mean), so it is
    identical at household and mother level — the family-size margin is the SAME
    object compared against DR's growth term either way. Reuses 02_transport."""
    return T.dr_decompose(hh_anchored(iso, y0, line), hh_anchored(iso, y1, line), line)


def chained(iso, line, method):
    rng = np.random.default_rng(SEED)
    W = waves_of(iso)
    rs = [decompose_pair(iso, a, b, line, method, rng) for a, b in zip(W[:-1], W[1:])]
    agg = lambda k: sum(x[k] for x in rs)
    return {"all": (agg("d_all"), agg("decline")),
            "child": (agg("d_child"), agg("child_decl")),
            "wk": (agg("d_wk"), agg("wk_decl"))}


def exact_available(iso):
    """EXACT chain feasible only if EVERY wave's roster carries a usable mother-id."""
    for y in waves_of(iso):
        p = CLEAN / f"roster_{iso}_{y}.parquet"
        if not p.exists():
            return False
        r = pd.read_parquet(p, columns=["is_child", "exact_mother"])
        kids = r[r.is_child == 1]
        if len(kids) == 0 or (kids.exact_mother > 0).mean() < 0.5:
            return False
    return True


def prob_vs_exact(iso):
    n_both = n_match = 0
    for y in waves_of(iso):
        p = CLEAN / f"roster_{iso}_{y}.parquet"
        if not p.exists():
            continue
        r = pd.read_parquet(p, columns=["is_child", "exact_mother", "prob_mother"])
        k = r[(r.is_child == 1) & (r.exact_mother > 0) & (r.prob_mother > 0)]
        n_both += len(k); n_match += int((k.exact_mother == k.prob_mother).sum())
    return (n_match / n_both) if n_both else np.nan


def run_country(iso):
    rosters = all((CLEAN / f"roster_{iso}_{y}.parquet").exists() for y in waves_of(iso))
    if not rosters:
        print(f"{iso}: missing roster parquet(s) -> skip (HH-only / not built)")
        return None
    methods = ["HH", "PROB"] + (["EXACT"] if exact_available(iso) else [])
    agree = prob_vs_exact(iso)
    rows = []
    print(f"=== {iso.upper()} mother-level ({'/'.join(methods)}); "
          f"PROB-EXACT agree {agree*100:.1f}%" if agree == agree else
          f"=== {iso.upper()} mother-level ({'/'.join(methods)})")
    for line in LF:
        for method in methods:
            c = chained(iso, line, method)
            for obj in ("all", "child", "wk"):
                marg, decl = c[obj]
                rows.append({"iso": iso, "line": line, "method": method, "object": obj,
                             "decline_pp": decl * 100, "kids_margin_pp": marg * 100,
                             "share": (marg / decl) if abs(decl) > 1e-9 else np.nan,
                             "prob_exact_agree": agree})
            a = c["all"]
            sh = f"{a[0]/a[1]*100:4.0f}%" if abs(a[1]) > 1e-9 else "  n/a"
            print(f"  ${line:.2f} {method:5s} all: decline {a[1]*100:+6.1f}pp | "
                  f"margin {a[0]*100:+6.2f}pp | share {sh}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"mother_compare_{iso}.csv", index=False)
    print(f"saved out/mother_compare_{iso}.csv")
    return df


if __name__ == "__main__":
    iso = sys.argv[1] if len(sys.argv) > 1 else "egy"
    run_country(iso)
