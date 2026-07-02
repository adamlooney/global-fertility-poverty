"""18_flavorB.py — Flavor B: cross-country borrowing for the no-consumption-
microdata countries the worldwide estimate most relies on (Bangladesh, Vietnam).

The IPUMS census gives the REAL children-per-household distribution at each census
(data/clean/ipums/hh_{iso}_{year}.parquet) but NO welfare. We borrow the
welfare--fertility relationship from a donor country with consumption microdata
("if Bangladesh had India's income--fertility gradient ..."): synthesize a
per-capita welfare for each census household from PIP's own mean and Gini (so the
LEVEL and dispersion are the country's own), with a Gaussian copula tying welfare
rank to the children count at the donor's Spearman gradient (the borrowed object).
Each wave is then anchored to its official PIP $3.00 headcount and the
rank-preserving children transport is chained across censuses, exactly as in the
micro layer. This replaces the synthetic-fertility model layer for these two
countries with real census fertility + an explicit, named borrowed gradient.

Donors: BGD <- IND (South Asia, consumption); VNM <- IDN (SE Asia, consumption).
Output: out/flavorB.csv + figures/tab_flavorB.tex + printed summary.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

_here = Path(__file__).resolve().parent
_t = _ilu.spec_from_file_location("transport", str(_here / "02_transport.py"))
transport = _ilu.module_from_spec(_t); _t.loader.exec_module(transport)
_r = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
runner = _ilu.module_from_spec(_r); _r.loader.exec_module(runner)

ROOT = _here.parents[0].parent if (_here.name == "code") else _here.parent
ROOT = _here.parent
IP = ROOT / "data" / "clean" / "ipums"
OUT = ROOT / "out"
DEST = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend/figures")
LINE = 3.00
SEED = 12345

# Flavor-B country: census years (IPUMS) and donor (consumption microdata)
SPEC = {
    "BGD": {"name": "Bangladesh", "donor": "IND", "donor_name": "India",
            "years": [1991, 2001, 2011]},
    "VNM": {"name": "Vietnam", "donor": "IDN", "donor_name": "Indonesia",
            "years": [1989, 1999, 2009, 2019]},
}


_PIPSRV = None
_ROSTER = {}
N_MAX = 400_000   # weighted-subsample census waves above this (distribution-level op)


def _pipsrv():
    global _PIPSRV
    if _PIPSRV is None:
        _PIPSRV = pd.read_csv(runner.PIP_SRV)
    return _PIPSRV


def pip_row(iso, year):
    """Nearest PIP national consumption row: (headcount, mean, gini, used_year)."""
    s = _pipsrv()
    s = s[(s.country_code == iso) & (s.reporting_level == "national")
          & (s.welfare_type == "consumption")]
    i = (s.reporting_year - year).abs().idxmin()
    row = s.loc[i]
    return float(row.headcount), float(row["mean"]), float(row.gini), int(row.reporting_year)


def load_roster(iso, year):
    """Census household roster, read once and (for large waves) weighted-
    subsampled to N_MAX so the per-gradient reruns are cheap. The transport is a
    distribution-level operation, so a weight-proportional subsample with rescaled
    weights leaves the headcount and the family-size share unchanged in expectation."""
    key = (iso, year)
    if key in _ROSTER:
        return _ROSTER[key]
    df = pd.read_parquet(IP / f"hh_{iso.lower()}_{year}.parquet")
    df = df.rename(columns={"serial": "hhid"})[
        ["hhid", "weight", "n_kids", "n_adults", "n_members", "urban"]]
    if len(df) > N_MAX:
        tot = float(df.weight.sum())
        df = df.sample(n=N_MAX, weights="weight", random_state=SEED).copy()
        df["weight"] = tot / len(df)
    _ROSTER[key] = df
    return df


def lognorm_musigma(mean, gini):
    """Lognormal (mu, sigma) implied by a mean and a Gini coefficient."""
    sigma = np.sqrt(2.0) * norm.ppf((gini + 1.0) / 2.0)
    mu = np.log(mean) - sigma ** 2 / 2.0
    return mu, sigma


def donor_gradient(iso):
    """Borrowed object: donor's Spearman corr between per-capita welfare and the
    children count, within urban/rural cells, averaged over the donor's waves."""
    cfg = runner.COUNTRIES[iso.lower()]
    anch = runner.load_anchored(iso.lower(), cfg, LINE, quiet=True)
    rhos = []
    for df in anch.values():
        for u in (0, 1):
            s = df[df.urban == u]
            if len(s) > 200 and s.n_kids.nunique() > 1:
                rk = pd.Series(s.welfare_pc.to_numpy()).rank().to_numpy()
                kk = pd.Series(s.n_kids.to_numpy()).rank().to_numpy()
                rhos.append(np.corrcoef(rk, kk)[0, 1])
    return float(np.mean(rhos))


def build_welfare(df, mean, gini, rho, seed):
    """Assign each census household a synthetic per-capita welfare: lognormal
    (PIP mean+gini) with welfare rank tied to children at correlation rho
    (Gaussian copula), within urban/rural cells. Returns df with `welfare`
    (household total) so the transport can hold it fixed and re-divide."""
    rng = np.random.default_rng(seed)
    mu, sig = lognorm_musigma(mean, gini)
    parts = []
    for _, g in df.groupby("urban"):
        g = g.copy()
        n = len(g)
        w = g.weight.to_numpy().astype(float)
        k = g.n_kids.to_numpy().astype(float)
        order = np.lexsort((rng.random(n), k))          # kids asc, random ties
        cw = np.cumsum(w[order])
        uk = np.empty(n)
        uk[order] = (cw - 0.5 * w[order]) / cw[-1]       # weighted kid rank
        zk = norm.ppf(np.clip(uk, 1e-6, 1 - 1e-6))
        zw = rho * zk + np.sqrt(max(1 - rho ** 2, 0.0)) * rng.standard_normal(n)
        uw = norm.cdf(zw)
        wpc = np.exp(mu + sig * norm.ppf(np.clip(uw, 1e-6, 1 - 1e-6)))
        g["welfare"] = wpc * g.n_members
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def anchored_wave(iso, year, rho, seed):
    df = load_roster(iso, year).copy()
    H, mean, gini, used = pip_row(iso, year)
    df = build_welfare(df, mean, gini, rho, seed)
    df, _ = transport.pip_anchor(df, H, LINE)
    return df, H, used


def chained(iso, spec, rho, seed=SEED):
    waves = {y: anchored_wave(iso, y, rho, seed)[0] for y in spec["years"]}
    ys = spec["years"]
    s = sum(transport.decompose(waves[a], waves[b], LINE)["d_sym"]
            for a, b in zip(ys[:-1], ys[1:]))

    def H(df):
        pw = df.weight * df.n_members
        return float((pw * (df.welfare_pc < LINE)).sum() / pw.sum())
    decl = H(waves[ys[0]]) - H(waves[ys[-1]])
    kids0 = np.average(waves[ys[0]].n_kids, weights=waves[ys[0]].weight)
    kids1 = np.average(waves[ys[-1]].n_kids, weights=waves[ys[-1]].weight)
    return s, decl, kids0, kids1


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for iso, spec in SPEC.items():
        rho = donor_gradient(spec["donor"])
        s, decl, k0, k1 = chained(iso, spec, rho)
        # donor sensitivity: +/- on rho (borrowed gradient is the key assumption)
        lo = chained(iso, spec, rho * 0.5)[0] / decl
        hi = chained(iso, spec, rho * 1.5)[0] / decl
        rows.append({
            "iso3": iso, "country": spec["name"], "donor": spec["donor_name"],
            "y0": spec["years"][0], "y1": spec["years"][-1],
            "donor_rho": rho, "kids0": k0, "kids1": k1,
            "decline": decl, "d_sym": s, "share": s / decl,
            "share_rho_lo": min(lo, hi), "share_rho_hi": max(lo, hi)})
        print(f"{spec['name']:11s} (donor {spec['donor_name']}, rho={rho:+.2f}): "
              f"kids/hh {k0:.2f}->{k1:.2f}, poverty decline {decl*100:.1f}pp, "
              f"family-size share {s/decl*100:.0f}% "
              f"[rho-sens {min(lo,hi)*100:.0f}-{max(lo,hi)*100:.0f}%]")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "flavorB.csv", index=False)

    # appendix table
    if DEST.exists():
        with open(DEST / "tab_flavorB.tex", "w", encoding="utf-8") as f:
            f.write("\\begin{table}[htbp]\\centering\n")
            f.write("\\caption{Cross-country borrowing for non-survey countries "
                    "(Flavor B)}\\label{tab:flavorB}\n")
            f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
            f.write("Country & Donor & Window & Kids/hh & Decline & "
                    "Family-size & Range \\\\\n")
            f.write(" & gradient & & ($t_0\\!\\to\\!t_1$) & (pp) & share (\\%) & "
                    "(\\%) \\\\\n\\midrule\n")
            for _, x in df.iterrows():
                f.write(f"{x.country} & {x.donor} & {int(x.y0)}--{int(x.y1)} & "
                        f"{x.kids0:.2f}--{x.kids1:.2f} & {x.decline*100:.0f} & "
                        f"{x.share*100:.0f} & {x.share_rho_lo*100:.0f}--"
                        f"{x.share_rho_hi*100:.0f} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
            f.write("\\begin{minipage}{0.92\\textwidth}\\footnotesize\n")
            f.write("\\vspace{4pt}Notes: Real IPUMS census children-per-"
                    "household distributions transported with a synthetic welfare "
                    "distribution: each census household's per-capita welfare is "
                    "drawn from a lognormal calibrated to the country's own PIP mean "
                    "and Gini, with welfare rank tied to the children count at the "
                    "donor country's Spearman gradient (the borrowed input), and "
                    "each wave anchored to its official PIP \\$3.00/day headcount. "
                    "``Range'' halves and inflates the borrowed gradient by 50\\%.\n")
            f.write("\\end{minipage}\n\\end{table}\n")
        print(f"\nwrote figures/tab_flavorB.tex")
    print("saved out/flavorB.csv")


if __name__ == "__main__":
    main()
