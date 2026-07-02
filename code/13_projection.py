"""13_projection.py — point 14: a mechanical 'remaining dividend' to 2030.

Holds household consumption fixed and asks how much MEASURED $3.00/day poverty
would fall by 2030 if the WPP-projected decline in the child share were realized.
This is a purely mechanical denominator-accounting projection — NOT a forecast,
and NOT a family-planning policy estimate. It answers only "where can the
denominator channel still move measured poverty, and where is it exhausted?"

Method: from each country's latest survey wave, scale every household's children
by the projected child-share ratio (under-15 share at 2030 / at the wave year,
linearly extrapolated from the WPP anchors; rank-preserving by construction
because the scaling is monotone), recompute per-capita at fixed total
consumption, and re-count the poor.

Output: out/projection_2030.csv + printed table.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent


def _load(fname, name):
    sp = _ilu.spec_from_file_location(name, str(_here / fname))
    m = _ilu.module_from_spec(sp); sp.loader.exec_module(m)
    return m


transport = _load("02_transport.py", "transport")
runner = _load("03_run_phase1.py", "runner")
LINE = runner.LINE
ROOT = _here.parent
OUT = ROOT / "out"
TARGET = 2030


def u_share(iso, year, p0in):
    """WPP under-15 share at `year` from a linear fit to the country's anchors
    (allows extrapolation to 2030; clipped to a sane band)."""
    p = p0in[p0in.iso3 == iso].sort_values("year")
    if len(p) < 2:
        return None
    b1, b0 = np.polyfit(p.year.to_numpy(float), p.u15_share.to_numpy(float), 1)
    return float(np.clip(b0 + b1 * year, 0.05, 0.60))


def main():
    p0in = pd.read_csv(ROOT / "data" / "clean" / "p0_inputs.csv")
    rows = []
    for iso, cfg in runner.COUNTRIES.items():
        try:
            anch = runner.load_anchored(iso, cfg, LINE, quiet=True)
        except Exception:  # noqa: BLE001
            continue
        ylast = cfg["waves"][-1]
        df = anch[ylast]
        u_now = u_share(iso.upper(), ylast, p0in)
        u_t = u_share(iso.upper(), TARGET, p0in)
        if not u_now or not u_t:
            continue
        ratio = min(u_t / u_now, 1.0)            # project DECLINE only (mechanical)
        pw = (df.weight * df.n_members).to_numpy()
        H_now = float((pw * (df.welfare_pc < LINE)).sum() / pw.sum())
        # scale children rank-preservingly (monotone), fixed total consumption
        k_t = np.round(df.n_kids.to_numpy() * ratio).astype(int)
        n_t = df.n_adults.to_numpy() + k_t
        wpc_t = np.where(n_t > 0, df.welfare.to_numpy() / n_t, np.inf)
        pw_t = df.weight.to_numpy() * n_t
        H_t = float((pw_t * (wpc_t < LINE)).sum() / pw_t.sum())
        rows.append(dict(iso3=iso, year=ylast, u_now=u_now, u_2030=u_t,
                         ratio=ratio,
                         kids_now=float(np.average(df.n_kids, weights=df.weight)),
                         kids_2030=float(np.average(k_t, weights=df.weight)),
                         H_now=H_now, H_2030=H_t, d_mech=H_now - H_t))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "projection_2030.csv", index=False)
    print("=== mechanical remaining dividend to 2030 (NOT a forecast) ===")
    print(df.round(4).to_string(index=False))
    pos = df[df.d_mech > 0]
    print(f"\nmedian mechanical reduction by 2030: {df.d_mech.median()*100:.2f}pp; "
          f"largest where the transition is least complete "
          f"({pos.sort_values('d_mech').iloc[-1].iso3.upper() if len(pos) else 'n/a'})")
    print("saved out/projection_2030.csv")


if __name__ == "__main__":
    main()
