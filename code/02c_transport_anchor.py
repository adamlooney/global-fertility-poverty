"""02c_transport_anchor.py — idea #2A: extend the fertility decomposition back (and
between/forward) using IPUMS census fertility anchored on a real consumption survey.

This is the international analog of the US paper's 05_main_longrun.do: hold one year's
REAL welfare distribution + consumption-fertility copula fixed (the consumption-survey
ANCHOR), impose another year's children-per-mother MARGINAL (the IPUMS CENSUS), and
read the fertility-only poverty margin. The census carries no income — exactly the US
"1900 case" — so every census year borrows income from the nearest survey.

Reuses the validated 02b engine end to end; only the TARGET marginal changes from a
second survey wave to the census mother_marg_{iso}_{year}.parquet.

  margin_pp = 100 * (H_cf - H_anchor)
    where H_cf imposes the census-year children-per-mother distribution on the anchor
    survey's mothers (rank-preserving within urban cells), recomputing per-capita welfare.
  Positive  -> census-year fertility is HIGHER than the anchor's, so poverty would be
               margin_pp higher at the anchor's living standards under that year's family
               sizes; i.e. the fertility decline from the census year to the anchor cut
               poverty by margin_pp. (Earlier census => larger positive, the extend-back
               result.)

Anchor side uses PROB mothers (the survey workhorse, consistent with the country tables);
the census target is EXACT (momloc). Comparability is checked at interior overlaps in
24_anchor_validation.py.
"""
import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_m = _ilu.spec_from_file_location("m02b", str(_here / "02b_transport_mother.py"))
M = _ilu.module_from_spec(_m); _m.loader.exec_module(M)

CLEAN = M.CLEAN
SEED = 12345


def census_marginal(iso, census_year):
    """Target children-per-mother marginal from the IPUMS census (EXACT via momloc)."""
    p = CLEAN / "ipums" / f"mother_marg_{iso}_{census_year}.parquet"
    cm = pd.read_parquet(p)
    return cm[["urban", "n_kids_mother", "weight"]].copy()


def _kpm(frame):
    w = frame.weight.to_numpy()
    return float((w * frame.n_kids_mother.to_numpy()).sum() / max(w.sum(), 1e-9))


def decompose_anchor(iso, anchor_year, census_year, line, method="PROB", rng=None):
    """Impose census-year fertility on the anchor survey; read the fertility margin."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    hh0 = M.hh_anchored(iso, anchor_year, line)
    m0, u0 = M.mother_frame(iso, anchor_year, method, hh0)
    m1 = census_marginal(iso, census_year)
    f = M.leg(hh0, m0, m1, u0, line, rng)        # impose census marginal on anchor
    margin = f["H_cf"] - f["H_base"]
    return dict(iso=iso, anchor_year=anchor_year, census_year=census_year, line=line,
                method=method, H_anchor=f["H_base"], H_cf=f["H_cf"],
                fertility_margin_pp=margin * 100,
                kpm_anchor=_kpm(m0), kpm_census=_kpm(m1),
                child_anchor=f["child_base"], child_cf=f["child_denom"])


if __name__ == "__main__":
    import sys
    iso = sys.argv[1] if len(sys.argv) > 1 else "idn"
    anchor = int(sys.argv[2]) if len(sys.argv) > 2 else M.waves_of(iso)[0]
    cen = int(sys.argv[3]) if len(sys.argv) > 3 else anchor
    r = decompose_anchor(iso, anchor, cen, 3.00)
    print(r)
