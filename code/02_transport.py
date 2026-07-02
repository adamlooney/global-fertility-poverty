"""02_transport.py — rank-preserving children transport on harmonized household tables.

Ported from the US paper's Stata `_transport_methods.do` (Fertility_and_Poverty), adapted
to the global design in PLAN.md:
  unit = household; transported margin = children 0-17 per household; adults and total
  household welfare held fixed; per-capita welfare and person weights recomputed; poverty
  evaluated person-weighted (all persons) and child-weighted at the PIP-anchored line.

Harmonized table schema (one row per household):
  hhid, weight, n_kids, n_adults, welfare (household total, native units), urban (0/1)

Key functions:
  pip_anchor(df, headcount, line)      -> df with welfare_pc in line units + rescale factor
  transport_pair(df0, df1, line, ...)  -> dict of effects (fwd on df0 given df1 target)
  decompose(df0, df1, line)            -> fwd + rev + symmetric + within/composition split
Tiebreakers: 'random' (seed 12345), 'welfare_asc', 'welfare_desc' (Manski-style bounds,
as in the US code: poor-first => upper bound on the fertility effect).
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SEED = 12345
CELL = "urban"          # transport cells (coarse by design; PLAN.md)


def weighted_quantile(values, weights, q):
    """Quantile of a weighted distribution (q in [0,1])."""
    o = np.argsort(values)
    v, w = np.asarray(values)[o], np.asarray(weights)[o]
    cw = np.cumsum(w)
    return float(np.interp(q * cw[-1], cw, v))


def person_headcount(welfare_pc, hh_weight, n_members, line):
    w = hh_weight * n_members
    return float(np.sum(w * (welfare_pc < line)) / np.sum(w))


def pip_anchor(df, official_headcount, line=3.00, es=None):
    """Rescale per-capita welfare so the person-weighted headcount at `line`
    matches the official PIP headcount. Returns (df, scale_factor) where
    welfare_pc is expressed in line units ($/day 2021 PPP equivalents).
    es: optional equivalence scale es(n_adults, n_kids) replacing household
    size as the welfare divisor (poverty still counts persons)."""
    df = df.copy()
    denom = es(df.n_adults, df.n_kids) if es is not None else df.n_members
    df["welfare_pc"] = df.welfare / denom
    pw = df.weight * df.n_members
    cut = weighted_quantile(df.welfare_pc, pw, official_headcount)
    if cut <= 0:
        # headcount percentile falls on zero/negative welfare; shift convention:
        # use the smallest positive cut to avoid sign flips, flag loudly
        pos = df.welfare_pc[df.welfare_pc > 0]
        if pos.empty:
            raise ValueError("pip_anchor: no positive welfare in survey")
        cut = pos.min()
        print("  WARNING: anchor quantile <= 0; using min positive welfare")
    scale = line / cut
    df["welfare_pc"] = df.welfare_pc * scale
    df["welfare"] = df.welfare * scale
    achieved = person_headcount(df.welfare_pc, df.weight, df.n_members, line)
    if abs(achieved - official_headcount) > 0.005:
        print(f"  WARNING: anchored headcount {achieved:.4f} vs official "
              f"{official_headcount:.4f} (mass point at the cut?)")
    return df, scale


def _latent_rank(df, rank_col, tiebreaker, rng):
    """Weighted CDF position of rank_col within cells (US _compute_weighted_rank)."""
    df = df.copy()
    if tiebreaker == "random":
        df["_tie"] = rng.random(len(df))
    elif tiebreaker == "welfare_asc":
        df["_tie"] = df.welfare_pc
    elif tiebreaker == "welfare_desc":
        df["_tie"] = -df.welfare_pc
    else:
        raise ValueError(tiebreaker)
    df = df.sort_values([CELL, rank_col, "_tie"])
    cum = df.groupby(CELL)["weight"].cumsum()
    tot = df.groupby(CELL)["weight"].transform("sum")
    df["latent_pct"] = cum / tot
    return df.drop(columns="_tie")


def _target_cdf(df, col="n_kids"):
    """Weighted CDF of col within cells: cell, k, cdf."""
    g = (df.groupby([CELL, col])["weight"].sum().rename("w").reset_index())
    g["cdf"] = g.groupby(CELL)["w"].cumsum() / g.groupby(CELL)["w"].transform("sum")
    return g[[CELL, col, "cdf"]].rename(columns={col: "k_target"})


# transported margin -> (household count column, how cf household size is rebuilt)
MARGIN_COL = {"kids": "n_kids", "adults": "n_adults", "total": "n_members"}


def _copula_assign(df0, df1, tiebreaker, rng, mcol="n_kids", n_q=10):
    """Conditional rank preservation: within cell x welfare-quantile-bin,
    CDF-match df0's `mcol` rank to df1's CONDITIONAL `mcol` distribution given
    the same welfare bin. Preserves the target wave's margin-given-welfare
    dependence (empirical copula at n_q resolution) instead of the
    unconditional rank. Returns df0 with m_cf."""
    parts = []
    for cell, d0c in df0.groupby(CELL):
        d1c = df1[df1[CELL] == cell]
        if d1c.empty:
            d0c = d0c.copy()
            d0c["m_cf"] = d0c[mcol]
            parts.append(d0c)
            continue
        # welfare-rank bins in each wave (weighted, person-weight basis
        # matches the headcount object)
        def bins(d):
            o = d.welfare_pc.rank(method="first").to_numpy()
            cw = d.weight.to_numpy()[np.argsort(o)].cumsum()
            pct = np.empty(len(d))
            pct[np.argsort(o)] = cw / cw[-1]
            return np.minimum((pct * n_q).astype(int), n_q - 1)
        d0c = d0c.assign(_qb=bins(d0c))
        d1c = d1c.assign(_qb=bins(d1c))
        for qb, sub0 in d0c.groupby("_qb"):
            sub1 = d1c[d1c._qb == qb]
            if sub1.empty:
                sub1 = d1c
            r0 = _latent_rank(sub0.drop(columns="_qb"), mcol, tiebreaker, rng)
            tgt = sub1.groupby(mcol)["weight"].sum()
            tcdf = (tgt.cumsum() / tgt.sum()).to_numpy()
            kv = tgt.index.to_numpy()
            idx = np.searchsorted(tcdf, r0.latent_pct.to_numpy() - 1e-12)
            r0["m_cf"] = kv[np.minimum(idx, len(kv) - 1)]
            parts.append(r0)
    return pd.concat(parts, ignore_index=True)


def transport_pair(df0, df1, line=3.00, tiebreaker="random",
                   es=None, c_offset=0.0, offset_mode="mult", method="rank",
                   margin="kids", adult_earn=0.0, hold_childless=False):
    """Impose df1's `margin` distribution on df0 (within cells), holding
    household consumption and the OTHER composition counts fixed.

    margin: 'kids' (default) transports children 0-17, adults fixed -> the
            fertility denominator; 'adults' transports adults, kids fixed ->
            the co-residence/nuclearization denominator (childless households
            participate here); 'total' transports household size directly ->
            the full household-size denominator (kids + adults + interaction).
            For 'adults'/'total' the fixed-resources assumption is WEAKER
            (adults earn) — pair with a larger c_offset and read as a bound.
    method: 'rank' (unconditional rank preservation) or 'copula' (conditional
            rank preservation within welfare deciles).
    es: optional equivalence scale es(n_adults, n_kids) welfare divisor.
    c_offset: consumption offset per removed unit of the transported margin
            (the brief's lambda). offset_mode='mult' (default): counterfactual
            budget = welfare*(1-c_offset)^(margin - m_cf). offset_mode='linear':
            the brief's C - lambda*(C/n)*(margin - m_cf), with break-even at
            lambda=1 (a removed child takes exactly their per-capita slot).

    Returns base/cf/within headcounts for the TOTAL population and, stratified
    by BASELINE household type, for persons in with-children vs childless
    households (the kids margin moves only the former; adults/total move both).
    """
    rng = np.random.default_rng(SEED)
    mcol = MARGIN_COL[margin]
    if method == "copula":
        out = _copula_assign(df0, df1, tiebreaker, rng, mcol=mcol)
    elif method == "rank":
        d0 = _latent_rank(df0, mcol, tiebreaker, rng)
        cdf = _target_cdf(df1, col=mcol)
        # CDF matching: smallest m_target whose cdf >= latent_pct (US joinby)
        m = d0.merge(cdf, on=CELL, how="left")
        m = m[m.latent_pct <= m.cdf + 1e-12]
        m = m.sort_values(["hhid", "cdf"]).groupby("hhid",
                                                   as_index=False).first()
        out = d0.merge(m[["hhid", "k_target"]], on="hhid", how="left")
        top = cdf.groupby(CELL)["k_target"].max().rename("k_top")
        out = out.merge(top, left_on=CELL, right_index=True)
        out["m_cf"] = out.k_target.fillna(out.k_top)
    else:
        raise ValueError(method)

    # CHILDLESS TAKEN AS GIVEN (child-centered reframe, 2026-06-13): hold
    # baseline-childless households fixed so the kids margin operates only on/
    # through households that have children. Guarantees the forward-leg numerator
    # is exactly the with-children population (zero childless leakage), so the
    # X/Y/Z aggregate's Y >= Z holds by construction. Without this, cells/pairs
    # where fertility ticks UP assign kids to childless households (real but off
    # the child-centered object). Only meaningful for the kids margin.
    if margin == "kids" and hold_childless:
        out["m_cf"] = np.where(out.n_kids.to_numpy() == 0, 0,
                               out.m_cf.to_numpy())

    # rebuild counterfactual household size from the transported margin
    if margin == "kids":
        n_cf = out.n_adults + out.m_cf
    elif margin == "adults":
        n_cf = out.m_cf + out.n_kids
    else:                                    # total
        n_cf = out.m_cf
    # do NOT drop n_cf == 0 households (would condition the baseline on the
    # counterfactual). Emptied households -> welfare_pc_cf = +inf, zero person
    # weight in the full cf; in the within variant they keep their old weight.
    removed = out[mcol] - out.m_cf
    if not c_offset:
        budget_cf = out.welfare
    elif offset_mode == "linear":
        # Brief's consumption offset: C_cf = C - lambda * s_h * (K - K_cf), with
        # s_h = C/n_members (a child's per-capita slot). Break-even is exactly
        # lambda=1 (removing a child also removes their average slot -> per-capita
        # unchanged); lambda=0 = full denominator effect; lambda=0.5 ~ half.
        # Symmetric across legs (removed<0 on the reverse leg adds budget). Clip
        # >=0 (only binds for lambda>1, which the break-even solver may probe).
        s_h = out.welfare / out.n_members
        budget_cf = (out.welfare - c_offset * s_h * removed).clip(lower=0.0)
    elif offset_mode == "mult":
        budget_cf = out.welfare * (1.0 - c_offset) ** removed
    else:
        raise ValueError(f"offset_mode={offset_mode!r}")
    # ADULTS EARN: children are ~pure dependents (fixed income is right), but
    # adults bring income, so the fixed-consumption transport is uninterpretable
    # for them. This is an APPENDIX BOUND only (the headline conditions on
    # children). adult_earn in [0,1] scales consumption with counterfactual TOTAL
    # size so the two endpoints are clean: 0 = adults are pure dependents
    # (mechanical, per-capita falls when adults added — the max-effect endpoint);
    # 1 = consumption scales with size so per-capita is UNCHANGED, i.e. the adult
    # margin is exactly ZERO (adults neutral — the no-effect endpoint). The
    # honest bound is [0, dependent-effect]. (Audit fix B2, 2026-06-13: the prior
    # (adults_cf/adults) form made ae=1 over-correct to a large opposite sign;
    # (n_cf/n_members) makes ae=1 a genuine no-op.)
    if margin == "adults" and adult_earn:
        n0 = out.n_members.where(out.n_members > 0, np.nan)
        scale = (n_cf / n0) ** adult_earn
        budget_cf = (budget_cf * scale).fillna(out.welfare)
    # equivalence scale needs (adults, kids); under 'total' the cf split is
    # unknown, so es falls back to per-capita (n_cf) for that margin
    if es is not None and margin != "total":
        a_cf = out.n_adults if margin == "kids" else out.m_cf
        k_cf = out.m_cf if margin == "kids" else out.n_kids
        denom_cf = es(a_cf, k_cf)
    else:
        denom_cf = n_cf
    wpc_cf = np.where(denom_cf > 0, budget_cf / denom_cf, np.inf)

    # verification target: df1's margin mean reweighted to df0's cell shares
    w0c = df0.groupby(CELL)["weight"].sum()
    t1c = df1.groupby(CELL).apply(lambda g: np.average(g[mcol],
                                                       weights=g.weight))
    margin_target = float((t1c * w0c).sum() / w0c.sum())

    # baseline household-type masks (fixed at df0 composition)
    haskid = (out.n_kids > 0).to_numpy()

    def strat_hc(wpc, npers, mask):
        w = out.weight.to_numpy() * npers
        sel = w * mask
        den = sel.sum()
        return float((sel * (np.asarray(wpc) < line)).sum() / den) \
            if den > 0 else np.nan

    nm = out.n_members.to_numpy()
    res = {
        "H_base": person_headcount(out.welfare_pc, out.weight, out.n_members, line),
        "H_cf": person_headcount(wpc_cf, out.weight, n_cf, line),
        "H_cf_within": person_headcount(wpc_cf, out.weight, out.n_members, line),
        # stratified by baseline type (with-children vs childless persons)
        "H_base_wk": strat_hc(out.welfare_pc, nm, haskid),
        "H_cf_wk": strat_hc(wpc_cf, n_cf.to_numpy(), haskid),
        "H_base_wok": strat_hc(out.welfare_pc, nm, ~haskid),
        "H_cf_wok": strat_hc(wpc_cf, n_cf.to_numpy(), ~haskid),
        "child_base": float(np.sum(out.weight * out.n_kids * (out.welfare_pc < line))
                            / max(np.sum(out.weight * out.n_kids), 1e-9)),
        "kids_mean_base": float(np.average(out.n_kids, weights=out.weight)),
        "kids_mean_cf": float(np.average(out.m_cf, weights=out.weight))
        if margin == "kids" else float(np.average(out.n_kids, weights=out.weight)),
        "kids_mean_target": margin_target if margin == "kids" else np.nan,
        "margin_mean_cf": float(np.average(out.m_cf, weights=out.weight)),
        "margin_mean_target": margin_target,
    }
    if margin == "kids":
        wk = out.weight.to_numpy()
        k0 = out.n_kids.to_numpy()
        kcf = out.m_cf.to_numpy()
        poor0 = (out.welfare_pc.to_numpy() < line)
        poorcf = (np.asarray(wpc_cf) < line)
        # full counterfactual child poverty (cf weights AND cf poverty status)
        res["child_cf"] = float((wk * kcf * poorcf).sum()
                                / max((wk * kcf).sum(), 1e-9))
        # DENOMINATOR channel only: baseline child weights, cf poverty status
        # (kids in shrunk households now have higher per-capita)
        res["child_denom"] = float((wk * k0 * poorcf).sum()
                                   / max((wk * k0).sum(), 1e-9))
        # COMPOSITION channel only: cf child weights, baseline poverty status
        # (the child pool reweights toward lower-fertility, richer households)
        res["child_comp"] = float((wk * kcf * poor0).sum()
                                  / max((wk * kcf).sum(), 1e-9))

        # EXTENSIVE vs INTENSIVE split (0->1 first-birth margin vs count among
        # those with >=1). Order-invariant at the HOUSEHOLD level via a single
        # coherent intermediate: reduce counts down to the 0/1 boundary (stop at
        # 1 for households that cross to childless), THEN cross. There is no
        # "extensive-first" path for a household (you cannot make a 3-kid hh
        # childless while holding its count at 3), so no Shapley is needed — the
        # intermediate H_int is unique and the split telescopes exactly.
        #   intensive = H_base - H_int  (effect of 2nd, 3rd, ... children)
        #   extensive = H_int  - H_cf   (effect of the last/first child, 1<->0)
        a = out.n_adults.to_numpy()
        W = out.welfare.to_numpy()
        k_int = np.where((kcf == 0) & (k0 >= 1), 1, kcf)
        n_int = a + k_int
        wpc_int = np.where(n_int > 0, W / n_int, np.inf)
        H_int = person_headcount(wpc_int, wk, n_int, line)
        res["H_int"] = H_int
        res["d_intensive"] = res["H_base"] - H_int
        res["d_extensive"] = H_int - res["H_cf"]
    return res


def sym_bounds(df0, df1, line=3.00):
    """Tiebreaker bounds on the symmetric kids-margin, paired COHERENTLY
    across legs. welfare_asc maximizes the forward (kids-removal) leg but
    minimizes the reverse (kids-adding) leg, and vice versa -- so applying
    one tiebreaker to both legs and averaging does NOT bound the random
    estimate (it collapses toward the middle). Bounds here are
    lo = (min over orderings of d_fwd + min of d_rev)/2 and hi likewise
    with maxima; the random-tiebreaker d_sym lies inside by construction."""
    d_fwd, d_rev = [], []
    for tb in ("welfare_asc", "welfare_desc"):
        f = transport_pair(df0, df1, line, tb)
        r = transport_pair(df1, df0, line, tb)
        d_fwd.append(f["H_base"] - f["H_cf"])
        d_rev.append(r["H_cf"] - r["H_base"])
    return {"d_sym_lo": 0.5 * (min(d_fwd) + min(d_rev)),
            "d_sym_hi": 0.5 * (max(d_fwd) + max(d_rev))}


def _lp_extreme(groups, masses, kvals, sense):
    """Transportation LP: assign target-kids masses to household groups.
    groups: DataFrame with columns [a, kstar, w] (adults, min poverty-
    inducing kids count, group weight). masses: array of target weight per
    kvals entry (same total as groups.w). Returns min or max of the
    person-weighted poor mass  sum x_{gk} (a_g+k) 1{k >= kstar_g}."""
    G, K = len(groups), len(kvals)
    a = groups.a.to_numpy(float)
    ks = groups.kstar.to_numpy(float)
    kv = np.asarray(kvals, float)
    w = groups.w.to_numpy(float)
    # float32 survey weights leave the two totals ~1e-8 apart, which makes
    # the doubly-stochastic system infeasible: renormalize masses to the
    # group total and drop the redundant last column constraint
    m = np.asarray(masses, float)
    m = m * (w.sum() / m.sum())
    cost = (a[:, None] + kv[None, :]) * (kv[None, :] >= ks[:, None])
    c = cost.ravel() * (1.0 if sense == "min" else -1.0)
    rows, cols, vals = [], [], []
    for g in range(G):                      # row sums = group weights
        rows += [g] * K
        cols += list(range(g * K, (g + 1) * K))
        vals += [1.0] * K
    for k in range(K - 1):                  # col sums = target masses
        rows += [G + k] * G
        cols += [g * K + k for g in range(G)]
        vals += [1.0] * G
    A = coo_matrix((vals, (rows, cols)), shape=(G + K - 1, G * K))
    b = np.concatenate([w, m[:-1]])
    res = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"manski LP failed: {res.message}")
    return res.fun if sense == "min" else -res.fun


def _cell_groups(d, line):
    """Collapse households to (adults, kstar) groups. kstar = smallest
    kids count making the household poor: welfare/(adults+k) < line."""
    x = d.welfare.to_numpy(float) / line - d.n_adults.to_numpy(float)
    kstar = np.maximum(np.floor(x).astype(int) + 1, 0)
    g = pd.DataFrame({"a": d.n_adults.to_numpy(int), "kstar": kstar,
                      "w": d.weight.to_numpy(float)})
    return g.groupby(["a", "kstar"], as_index=False)["w"].sum()


def manski_bounds(df0, df1, line=3.00, mode="full"):
    """Exact bounds on the counterfactual headcount when df1's children
    distribution is imposed on df0 (within cells), over the unidentified
    assignment. The denominator (total persons) is pinned by the target
    marginal, so the headcount is linear in the coupling and the extremes
    solve small transportation LPs on (adults, kstar) groups.

    mode='full': any coupling consistent with the target marginal
      (assumption-free Manski bounds).
    mode='rank': maintain rank preservation in current kids; optimize only
      over tie-breaking within equal-kids groups (each current-k group is
      matched to its fixed band of the target CDF).
    Returns {'H_cf_min','H_cf_max'}."""
    num_lo = num_hi = 0.0
    denom = 0.0
    for cell, d0c in df0.groupby(CELL):
        d1c = df1[df1[CELL] == cell]
        tgt = d1c.groupby("n_kids")["weight"].sum()
        kvals = tgt.index.to_numpy(int)
        W0 = d0c.weight.sum()
        masses = (tgt / tgt.sum() * W0).to_numpy(float)
        denom += float((d0c.weight * d0c.n_adults).sum()) \
            + float((masses * kvals).sum())
        if mode == "full":
            grp = _cell_groups(d0c, line)
            num_lo += _lp_extreme(grp, masses, kvals, "min")
            num_hi += _lp_extreme(grp, masses, kvals, "max")
        elif mode == "rank":
            # band of the target CDF owned by each current-kids tie group
            cum1 = np.concatenate([[0.0], np.cumsum(masses)]) / W0
            order = np.argsort(d0c.n_kids.to_numpy())
            d0s = d0c.iloc[order]
            shares = d0s.groupby("n_kids")["weight"].sum() / W0
            hi_edges = shares.cumsum().to_numpy()
            lo_edges = np.concatenate([[0.0], hi_edges[:-1]])
            for (kj, lo), hi in zip(zip(shares.index, lo_edges), hi_edges):
                sub = d0s[d0s.n_kids == kj]
                # overlap of (lo,hi] with each target interval
                ov = (np.minimum(hi, cum1[1:]) -
                      np.maximum(lo, cum1[:-1])).clip(min=0.0) * W0
                if ov.sum() <= 0:
                    continue
                keep = ov > 1e-12 * ov.sum()
                ov = ov[keep] * (sub.weight.sum() / ov[keep].sum())
                grp = _cell_groups(sub, line)
                num_lo += _lp_extreme(grp, ov, kvals[keep], "min")
                num_hi += _lp_extreme(grp, ov, kvals[keep], "max")
        else:
            raise ValueError(mode)
    return {"H_cf_min": num_lo / denom, "H_cf_max": num_hi / denom}


def manski_sym(df0, df1, line=3.00, mode="full"):
    """Bounds on the symmetric kids-margin d_sym = 1/2(d_fwd + d_rev):
    fwd leg bounded via extremes of H_cf(df0<-df1 kids), rev leg via
    extremes of H_cf(df1<-df0 kids); coherent pairing by construction."""
    pw0 = df0.weight * df0.n_members
    pw1 = df1.weight * df1.n_members
    H0 = float(np.sum(pw0 * (df0.welfare_pc < line)) / pw0.sum())
    H1 = float(np.sum(pw1 * (df1.welfare_pc < line)) / pw1.sum())
    f = manski_bounds(df0, df1, line, mode)
    r = manski_bounds(df1, df0, line, mode)
    return {f"{mode}_lo": 0.5 * ((H0 - f["H_cf_max"]) + (r["H_cf_min"] - H1)),
            f"{mode}_hi": 0.5 * ((H0 - f["H_cf_min"]) + (r["H_cf_max"] - H1))}


def dr_decompose(df0, df1, line=3.00):
    """Datt-Ravallion growth/redistribution decomposition on the same anchored
    tables (Shapley/symmetric averaging over base years). The comparator
    exhibit: the family-size denominator effect sits inside DR's "growth"
    term, because shrinking households mechanically raise mean per-capita
    welfare. Returns growth and redistribution components of H1 - H0.

    P(mu, L) is computed on microdata by rescaling a wave's per-capita
    welfare to the other wave's (person-weighted) mean: P(mu0, L1) =
    headcount of wave-1 welfare_pc * (mu0/mu1)."""
    pw0, pw1 = df0.weight * df0.n_members, df1.weight * df1.n_members
    mu0 = float(np.average(df0.welfare_pc, weights=pw0))
    mu1 = float(np.average(df1.welfare_pc, weights=pw1))

    def H(df, scale):
        return person_headcount(df.welfare_pc * scale, df.weight,
                                df.n_members, line)

    H00, H11 = H(df0, 1.0), H(df1, 1.0)           # P(mu0,L0), P(mu1,L1)
    H10 = H(df0, mu1 / mu0)                        # P(mu1, L0)
    H01 = H(df1, mu0 / mu1)                        # P(mu0, L1)
    growth = 0.5 * ((H10 - H00) + (H11 - H01))
    redist = 0.5 * ((H01 - H00) + (H11 - H10))
    return {"dr_growth": growth, "dr_redist": redist,
            "dr_resid_check": (H11 - H00) - growth - redist,
            "mu0": mu0, "mu1": mu1}


def _resize_to(df_src, df_tgt, line=3.00, tiebreaker="random"):
    """Return df_src with its children distribution replaced by df_tgt's
    (rank-preserving within cells, the SAME object transport_pair builds),
    recomputing welfare_pc at fixed total welfare. Used to build the
    family-size-fixed distribution for dr_family."""
    rng = np.random.default_rng(SEED)
    d0 = _latent_rank(df_src, "n_kids", tiebreaker, rng)
    cdf = _target_cdf(df_tgt, col="n_kids")
    m = d0.merge(cdf, on=CELL, how="left")
    m = m[m.latent_pct <= m.cdf + 1e-12]
    m = m.sort_values(["hhid", "cdf"]).groupby("hhid", as_index=False).first()
    out = d0.merge(m[["hhid", "k_target"]], on="hhid", how="left")
    top = cdf.groupby(CELL)["k_target"].max().rename("k_top")
    out = out.merge(top, left_on=CELL, right_index=True)
    k_cf = out.k_target.fillna(out.k_top)
    n_cf = out.n_adults + k_cf
    out = out.copy()
    out["n_kids"] = k_cf
    out["n_members"] = n_cf
    out["welfare_pc"] = np.where(n_cf > 0, out.welfare / n_cf, np.inf)
    return out


def dr_family(df0, df1, line=3.00):
    """Datt-Ravallion RECLASSIFICATION (point 11): how much of DR's GROWTH term
    is the family-size denominator. Build a family-size-fixed counterfactual by
    resizing one wave to the other's children distribution (the same transported
    objects d_sym uses), rerun DR, and take reclassified growth =
    growth(observed) - growth(family-size-fixed), symmetrized over which wave is
    resized. Compare reclassified_growth to the headcount object d_sym as a
    consistency check: a small gap is expected (DR growth is a mean-shift object,
    d_sym a headcount-at-line object), not exact equality.

    fwd leg: resize df0 to df1's families (df0 already at df1 family sizes -> the
      remaining mu change is non-demographic). rev leg: resize df1 back to df0's
      families. Both give growth_fixed < growth_obs, so reclassified > 0."""
    obs = dr_decompose(df0, df1, line)
    df0f = _resize_to(df0, df1, line)         # df0 at df1's family sizes
    df1f = _resize_to(df1, df0, line)         # df1 back at df0's family sizes
    fix_fwd = dr_decompose(df0f, df1, line)
    fix_rev = dr_decompose(df0, df1f, line)
    rc_fwd = obs["dr_growth"] - fix_fwd["dr_growth"]
    rc_rev = obs["dr_growth"] - fix_rev["dr_growth"]
    return {
        "dr_growth_obs": obs["dr_growth"], "dr_redist_obs": obs["dr_redist"],
        "dr_growth_fix_fwd": fix_fwd["dr_growth"],
        "dr_growth_fix_rev": fix_rev["dr_growth"],
        "dr_redist_fix_fwd": fix_fwd["dr_redist"],
        "dr_redist_fix_rev": fix_rev["dr_redist"],
        "reclassified_fwd": rc_fwd, "reclassified_rev": rc_rev,
        "reclassified_growth": 0.5 * (rc_fwd + rc_rev),
    }


def decompose(df0, df1, line=3.00, tiebreaker="random", es=None, c_offset=0.0,
              offset_mode="mult", method="rank", margin="kids", adult_earn=0.0):
    """Full pair decomposition: fwd (df1 margin on df0), rev (df0 margin on
    df1), symmetric average, within/composition split, and the symmetric
    margin effect stratified by baseline household type (with-children vs
    childless persons). `margin` in {kids, adults, total}. `adult_earn`
    scales consumption with adults for the adult margin (0=dependents,
    1=full earners)."""
    fwd = transport_pair(df0, df1, line, tiebreaker, es=es, c_offset=c_offset,
                         offset_mode=offset_mode, method=method, margin=margin,
                         adult_earn=adult_earn)
    rev = transport_pair(df1, df0, line, tiebreaker, es=es, c_offset=c_offset,
                         offset_mode=offset_mode, method=method, margin=margin,
                         adult_earn=adult_earn)
    H0, H1 = fwd["H_base"], rev["H_base"]
    d_fwd = H0 - fwd["H_cf"]                 # decline delivered by the margin
    d_rev = rev["H_cf"] - H1

    def sym_strat(key, base):
        df_, dr_ = (fwd[base] - fwd[key]), (rev[key] - rev[base])
        return 0.5 * (df_ + dr_)

    out = {
        "margin": margin,
        "H0": H0, "H1": H1, "decline": H0 - H1,
        "d_fwd": d_fwd, "d_rev": d_rev, "d_sym": 0.5 * (d_fwd + d_rev),
        "share_sym": 0.5 * (d_fwd + d_rev) / (H0 - H1) if abs(H0 - H1) > 1e-6 else np.nan,
        "d_within_fwd": H0 - fwd["H_cf_within"],
        "d_comp_fwd": fwd["H_cf_within"] - fwd["H_cf"],
        # stratified symmetric margin effect by baseline household type
        "H0_wk": fwd["H_base_wk"], "H0_wok": fwd["H_base_wok"],
        "d_sym_wk": sym_strat("H_cf_wk", "H_base_wk"),
        "d_sym_wok": sym_strat("H_cf_wok", "H_base_wok"),
        "verify_margin_cf_vs_target": fwd["margin_mean_cf"] - fwd["margin_mean_target"],
    }
    if margin == "kids":
        out["child_H0"] = fwd["child_base"]
        out["child_H1"] = rev["child_base"]
        out["d_child_fwd"] = fwd["child_base"] - fwd["child_cf"]
        out["verify_kids_cf_vs_target"] = fwd["kids_mean_cf"] - fwd["kids_mean_target"]
    return out


def hhtype_decompose(df0, df1, line=3.00):
    """Descriptive (no transport) decomposition of the TOTAL poverty change
    into within-type rate changes and a between-type composition shift, using
    household type = with-children (n_kids>0) vs childless. Shapley/symmetric
    over base year. The composition term is the demographic 'more people in
    low-poverty childless households' channel that a pooled number hides.

      H = s_C H_C + s_N H_N   (C=with-children, N=childless; s=person share)
      dH = [s_bar . dH_type]  (within)  +  [ds_type . H_bar_type]  (between)
    """
    def parts(df):
        pw = (df.weight * df.n_members).to_numpy()
        poor = (df.welfare_pc < line).to_numpy()
        c = (df.n_kids > 0).to_numpy()
        sC = (pw * c).sum() / pw.sum()
        HC = (pw * poor * c).sum() / max((pw * c).sum(), 1e-9)
        HN = (pw * poor * ~c).sum() / max((pw * ~c).sum(), 1e-9)
        return sC, 1 - sC, HC, HN, (pw * poor).sum() / pw.sum()
    sC0, sN0, HC0, HN0, H0 = parts(df0)
    sC1, sN1, HC1, HN1, H1 = parts(df1)
    sCb, sNb = 0.5 * (sC0 + sC1), 0.5 * (sN0 + sN1)
    HCb, HNb = 0.5 * (HC0 + HC1), 0.5 * (HN0 + HN1)
    within = sCb * (HC1 - HC0) + sNb * (HN1 - HN0)
    between = (sC1 - sC0) * HCb + (sN1 - sN0) * HNb
    return {
        "H0": H0, "H1": H1, "decline": H0 - H1,
        "within": -within, "composition": -between,    # sign: + = poverty fell
        "resid_check": (H1 - H0) - within - between,
        "share_childless0": sN0, "share_childless1": sN1,
        "H_withkids0": HC0, "H_withkids1": HC1,
        "H_childless0": HN0, "H_childless1": HN1,
    }
