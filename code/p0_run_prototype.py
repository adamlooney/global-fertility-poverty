"""p0_run_prototype.py — Phase 0 feasibility prototype.

For each country and reference year (1990, 2019), simulates a synthetic household
population consistent with:
  - PIP person-weighted distribution of per-capita consumption
    (anchored: headcount at $3.00 matches official; Gini matches official),
  - UN/WPP children (under-15) and adults per household (kbar, abar),
  - DHS fertility-wealth gradient (TFR lowest/highest quintile ratio) via a
    Gaussian copula between household total consumption and children.

Then applies the rank-preserving transport of the children distribution between
1990 and 2019 (both directions), holding household total consumption and adults
fixed, recomputes per-capita consumption and person-weighted headcounts, and
reports the family-size "denominator" contribution to the poverty decline,
split into within-household and composition effects.

Variants: baseline / rho=0 (no gradient) / gradient x1.25 / NB dispersion 1.2, 2.0
/ consumption offset 5%, 10% per removed child.

Outputs: out/p0_country_results.csv, out/p0_aggregate.csv, printed summary.
Fixed seeds; validation block at end (model vs PIP at $2.15, hh size vs UN).
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

N = 200_000
MAIN_LINE = 3.00
VAL_LINE = 2.15

VARIANTS = {
    "baseline":   dict(phi=1.5, rho_mode="dhs",  grad_mult=1.0, c_offset=0.0),
    "rho0":       dict(phi=1.5, rho_mode="zero", grad_mult=1.0, c_offset=0.0),
    "grad_x125":  dict(phi=1.5, rho_mode="dhs",  grad_mult=1.25, c_offset=0.0),
    # gradient on TOTAL household consumption quintiles (DHS wealth-index
    # reading: assets ~ total resources) — the amplification end of the bound
    "grad_totC":  dict(phi=1.5, rho_mode="totC", grad_mult=1.0, c_offset=0.0),
    "disp_12":    dict(phi=1.2, rho_mode="dhs",  grad_mult=1.0, c_offset=0.0),
    "disp_20":    dict(phi=2.0, rho_mode="dhs",  grad_mult=1.0, c_offset=0.0),
    "offset_05":  dict(phi=1.5, rho_mode="dhs",  grad_mult=1.0, c_offset=0.05),
    "offset_10":  dict(phi=1.5, rho_mode="dhs",  grad_mult=1.0, c_offset=0.10),
}


def seed_for(iso: str, year: int) -> int:
    return zlib.crc32(f"{iso}_{year}_p0".encode())


def nb_quantile(u: np.ndarray, mean: float, phi: float) -> np.ndarray:
    """Quantile of a count distribution with given mean and var = phi*mean.

    Table-based: counts are small integers, so build the CDF once and
    searchsorted — orders of magnitude faster than scipy's discrete ppf.
    """
    mean = max(mean, 1e-6)
    kmax = int(mean + 12 * np.sqrt(phi * mean)) + 3
    ks = np.arange(kmax)
    if phi <= 1.001:
        cdf = stats.poisson.cdf(ks, mean)
    else:
        p = 1.0 / phi
        r = mean * p / (1.0 - p)
        cdf = stats.nbinom.cdf(ks, r, p)
    return np.searchsorted(cdf, u, side="left").astype(np.float64)


def wgini(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w)
    P = cw / cw[-1]
    cxw = np.cumsum(x * w)
    L = cxw / cxw[-1]
    P0 = np.concatenate([[0.0], P[:-1]])
    L0 = np.concatenate([[0.0], L[:-1]])
    return float(1.0 - np.sum((P - P0) * (L + L0)))


def whead(x: np.ndarray, w: np.ndarray, line: float) -> float:
    return float(np.sum(w * (x < line)) / np.sum(w))


def quintile_child_ratio(x: np.ndarray, w: np.ndarray, k: np.ndarray) -> float:
    """Mean children/hh in bottom vs top person-weighted consumption quintile."""
    o = np.argsort(x)
    P = np.cumsum(w[o]) / np.sum(w)
    q1 = o[P <= 0.2]
    q5 = o[P > 0.8]
    m1, m5 = k[q1].mean(), k[q5].mean()
    return float(m1 / max(m5, 1e-9))


def quintile_child_ratio_totC(C: np.ndarray, k: np.ndarray) -> float:
    """Mean children/hh in bottom vs top quintile of TOTAL household consumption
    (household-weighted, as DHS wealth-index tabulations are)."""
    o = np.argsort(C)
    nq = len(C) // 5
    m1, m5 = k[o[:nq]].mean(), k[o[-nq:]].mean()
    return float(m1 / max(m5, 1e-9))


class Cell:
    """Simulated household population for one (country, year, variant)."""

    def __init__(self, row: pd.Series, phi: float, rho_target_ratio: float | None,
                 target_mode: str = "percap"):
        self.row = row
        self.phi = phi
        self.target_mode = target_mode
        rng = np.random.default_rng(seed_for(row.iso3, int(row.year)))
        z = rng.standard_normal((N, 3))
        self.zC = z[:, 0]
        self.z2 = z[:, 1]                      # copula partner for children
        self.u_a = stats.norm.cdf(z[:, 2])     # adults rank, independent
        self.a = 1 + nb_quantile(self.u_a, max(row.abar - 1.0, 0.05), 1.0)
        self.ratio_target = rho_target_ratio   # None => rho fixed at 0
        self.calibrate()

    # children rank from copula given rho
    def u_k(self, rho: float) -> np.ndarray:
        zk = rho * self.zC + np.sqrt(1 - rho ** 2) * self.z2
        return stats.norm.cdf(zk)

    def k_of(self, rho: float) -> np.ndarray:
        k = nb_quantile(self.u_k(rho), self.row.kbar, self.phi)
        return k

    def build(self, mu: float, sigma: float, k: np.ndarray):
        n = self.a + k
        C = np.exp(mu + sigma * self.zC)
        x = C / n
        return n, C, x

    def calibrate(self) -> None:
        r = self.row
        sigma = np.sqrt(2) * stats.norm.ppf((r.gini + 1) / 2)
        rho = 0.0 if self.ratio_target is None else -0.3
        mu = np.log(max(r["mean"], 0.1))
        k = self.k_of(rho)
        # rho and sigma: gini and quintile ratio are invariant to mu
        for _ in range(3):
            if self.ratio_target is not None:
                lo, hi = -0.92, 0.0
                for _ in range(24):
                    rho = 0.5 * (lo + hi)
                    k = self.k_of(rho)
                    n, C, x = self.build(mu, sigma, k)
                    if self.target_mode == "totC":
                        ratio = quintile_child_ratio_totC(C, k)
                    else:
                        ratio = quintile_child_ratio(x, n, k)
                    if ratio < self.ratio_target:
                        hi = rho        # need more negative rho
                    else:
                        lo = rho
            lo, hi = 0.3 * sigma, 3.0 * sigma + 0.2
            for _ in range(24):
                sigma = 0.5 * (lo + hi)
                n, C, x = self.build(mu, sigma, k)
                if wgini(x, n) < r.gini:
                    lo = sigma
                else:
                    hi = sigma
        # mu: anchor headcount at the main line (n fixed; x scales with e^mu)
        n, C, x = self.build(mu, sigma, k)
        x1 = x / np.exp(mu)
        lo, hi = mu - 4.0, mu + 4.0
        for _ in range(40):
            mu = 0.5 * (lo + hi)
            if whead(x1 * np.exp(mu), n, MAIN_LINE) > r.headcount:
                lo = mu
            else:
                hi = mu
        self.mu, self.sigma, self.rho = mu, sigma, rho
        self.k = k
        self.n, self.C, self.x = self.build(mu, sigma, k)

    def transport(self, target_kbar: float, c_offset: float):
        """Counterfactual: children distribution moved to target year, ranks kept."""
        k_cf = nb_quantile(self.u_k(self.rho), target_kbar, self.phi)
        C_cf = self.C * (1.0 - c_offset) ** (self.k - k_cf)
        n_cf = self.a + k_cf
        x_cf = C_cf / n_cf
        return k_cf, n_cf, x_cf


def run() -> None:
    inputs = pd.read_csv(CLEAN / "p0_inputs.csv")
    results = []
    for vname, v in VARIANTS.items():
        if vname.startswith("offset") or vname == "baseline":
            base_variant = "baseline"
        cells = {}
        # offsets reuse the baseline calibration (offset hits only counterfactual C)
        calib_key = (v["phi"], v["rho_mode"], v["grad_mult"])
        for _, r in inputs.iterrows():
            ratio = None if v["rho_mode"] == "zero" else (
                1.0 + (r.dhs_ratio - 1.0) * v["grad_mult"])
            key = (r.iso3, r.year, calib_key)
            if key not in CELL_CACHE:
                mode = "totC" if v["rho_mode"] == "totC" else "percap"
                CELL_CACHE[key] = Cell(r, v["phi"], ratio, target_mode=mode)
            cells[(r.iso3, int(r.year))] = CELL_CACHE[key]

        for iso in inputs.iso3.unique():
            c0, c1 = cells[(iso, 1990)], cells[(iso, 2019)]
            r0 = inputs[(inputs.iso3 == iso) & (inputs.year == 1990)].iloc[0]
            r1 = inputs[(inputs.iso3 == iso) & (inputs.year == 2019)].iloc[0]
            for line, tag in [(MAIN_LINE, "300"), (VAL_LINE, "215")]:
                H0 = whead(c0.x, c0.n, line)
                H1 = whead(c1.x, c1.n, line)
                # forward: 2019 children distribution on 1990 households
                k_cf, n_cf, x_cf = c0.transport(r1.kbar, v["c_offset"])
                Hcf_full = whead(x_cf, n_cf, line)
                Hcf_within = whead(x_cf, c0.n, line)
                d_fwd = H0 - Hcf_full
                d_fwd_within = H0 - Hcf_within
                # reverse: 1990 children distribution on 2019 households
                k_cfr, n_cfr, x_cfr = c1.transport(r0.kbar, v["c_offset"])
                d_rev = whead(x_cfr, n_cfr, line) - H1
                d_sym = 0.5 * (d_fwd + d_rev)
                results.append(dict(
                    variant=vname, iso3=iso, line=line,
                    H0=H0, H1=H1, decline=H0 - H1,
                    d_fwd=d_fwd, d_rev=d_rev, d_sym=d_sym,
                    d_within_fwd=d_fwd_within,
                    d_comp_fwd=d_fwd - d_fwd_within,
                    share=d_sym / (H0 - H1) if abs(H0 - H1) > 1e-4 else np.nan,
                    pop0=r0["pop"], pop1=r1["pop"],
                    rho=c0.rho, sigma0=c0.sigma,
                    kbar0=r0.kbar, kbar1=r1.kbar,
                ))
        print(f"variant {vname} done", file=sys.stderr)

    res = pd.DataFrame(results)
    res.to_csv(OUT / "p0_country_results.csv", index=False)

    # aggregate per variant x line
    agg_rows = []
    for (vname, line), g in res.groupby(["variant", "line"]):
        W0, W1 = g.pop0.sum(), g.pop1.sum()
        H0a = (g.H0 * g.pop0).sum() / W0
        H1a = (g.H1 * g.pop1).sum() / W1
        D = H0a - H1a
        F_fwd = (g.d_fwd * g.pop0).sum() / W0
        F_rev = (g.d_rev * g.pop1).sum() / W1
        F_sym = 0.5 * (F_fwd + F_rev)
        Fw = (g.d_within_fwd * g.pop0).sum() / W0
        agg_rows.append(dict(
            variant=vname, line=line, H0_agg=H0a, H1_agg=H1a, decline_pp=100 * D,
            fert_fwd_pp=100 * F_fwd, fert_rev_pp=100 * F_rev,
            fert_sym_pp=100 * F_sym, share_fwd=F_fwd / D, share_rev=F_rev / D,
            share_sym=F_sym / D, share_within_fwd=Fw / D,
            poor_m_explained=(g.d_fwd * g.pop0).sum() / 1e6,
        ))
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(OUT / "p0_aggregate.csv", index=False)

    print("\n=== HEADLINE (20-country aggregate) ===")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(agg[["variant", "line", "decline_pp", "fert_sym_pp", "share_fwd",
                   "share_rev", "share_sym", "share_within_fwd",
                   "poor_m_explained"]].to_string(index=False))

    print("\n=== BASELINE COUNTRY DETAIL ($3.00) ===")
    b = res[(res.variant == "baseline") & (res.line == MAIN_LINE)]
    cols = ["iso3", "H0", "H1", "decline", "d_sym", "share", "rho",
            "kbar0", "kbar1"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(b[cols].sort_values("share", ascending=False).to_string(index=False))

    # validation block
    print("\n=== VALIDATION ===")
    inputs2 = pd.read_csv(CLEAN / "p0_inputs.csv")
    b215 = res[(res.variant == "baseline") & (res.line == VAL_LINE)]
    merged = b215.merge(
        inputs2[inputs2.year == 1990][["iso3", "hc_215"]], on="iso3")
    merged["dev215"] = (merged.H0 - merged.hc_215) * 100
    print("model vs official $2.15 headcount 1990 (pp, not anchored):")
    print(merged[["iso3", "H0", "hc_215", "dev215"]]
          .round(3).to_string(index=False))
    print(f"median |dev| = {merged.dev215.abs().median():.1f}pp")
    for (iso, yr), cell in list(CELL_CACHE.items())[:0]:
        pass
    hh_chk = []
    for _, r in inputs2.iterrows():
        key = (r.iso3, r.year, (1.5, "dhs", 1.0))
        if key in CELL_CACHE:
            cell = CELL_CACHE[key]
            hh_chk.append((r.iso3, r.year, cell.n.mean(), r.avg_hh_size))
    hh = pd.DataFrame(hh_chk, columns=["iso3", "year", "sim_hh", "un_hh"])
    hh["dev_pct"] = 100 * (hh.sim_hh - hh.un_hh) / hh.un_hh
    print(f"\nsim avg household size vs UN: median |dev| = "
          f"{hh.dev_pct.abs().median():.1f}%  max = {hh.dev_pct.abs().max():.1f}%")


CELL_CACHE: dict = {}

if __name__ == "__main__":
    run()
