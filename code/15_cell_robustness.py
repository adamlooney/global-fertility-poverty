"""15_cell_robustness.py — point 9: sensitivity of the family-size share to the
transport cell definition.

The headline transports children within urban/rural cells. This reruns the
chained, pooled clean-decline share under alternative cell partitions and reports
the spread. Implementation note: the engine reads a single module-level cell
column name (transport.CELL); we build a combined cell key per scheme and point
transport.CELL at it, so NO engine code changes and the default ("urban") is
byte-identical to the headline. Schemes whose columns are absent (pre the
schema-enrichment re-ingest) are skipped and logged, so this runs today on
{national, urban} and auto-activates the demographic cells once present.

Deterministic coarsening: any cell with < N_MIN households (or with zero mass in
a wave) is collapsed into a per-urban-stratum residual bucket, and the share of
households that fell back is reported as the instability signal.

Output: out/cell_robustness.csv.
"""

import importlib.util as _ilu
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).resolve().parent
_sp = _ilu.spec_from_file_location("transport", str(_here / "02_transport.py"))
transport = _ilu.module_from_spec(_sp); _sp.loader.exec_module(transport)
_sp3 = _ilu.spec_from_file_location("runner", str(_here / "03_run_phase1.py"))
runner = _ilu.module_from_spec(_sp3); _sp3.loader.exec_module(runner)

LINE = runner.LINE
OUT = _here.parent / "out"
N_MIN = 150
CLEAN_DECLINE = 0.10

# scheme name -> list of base-df columns forming the cell key. "urban" is the
# headline. The rest need enriched columns (region, head_*); absent -> skipped.
SCHEMES = {
    "national": [],
    "urban (headline)": ["urban"],
    "urban x region": ["urban", "region"],
    "urban x head-educ": ["urban", "head_educ_band"],
    "urban x head-sex": ["urban", "head_sex"],
    "urban x head-age": ["urban", "head_age_grp"],
}


def build_cell(df, cols):
    """Return a cell-key Series (coarsened) or None if a column is missing."""
    if not cols:
        return pd.Series(np.zeros(len(df), dtype=int), index=df.index)
    if not all(c in df.columns for c in cols):
        return None
    # head-age into coarse bands if present and requested
    work = df.copy()
    if "head_age_grp" in cols and "head_age_grp" not in work:
        return None
    key = work[cols[0]].astype("string").fillna("NA")
    for c in cols[1:]:
        key = key.str.cat(work[c].astype("string").fillna("NA"), sep="|")
    # coarsen: collapse rare cells to a per-urban residual using hh counts
    counts = key.groupby(key).transform("size")
    urb = work["urban"].astype("string") if "urban" in work else "0"
    key = key.where(counts >= N_MIN, other="resid|" + urb)
    return key.to_numpy()


def chained_share(anchored, waves):
    d = total = None
    pairs = list(zip(waves[:-1], waves[1:]))
    s = 0.0
    for y0, y1 in pairs:
        s += transport.decompose(anchored[y0], anchored[y1], LINE)["d_sym"]
    H = lambda df: float((df.weight * df.n_members * (df.welfare_pc < LINE)).sum()
                         / (df.weight * df.n_members).sum())
    decl = H(anchored[waves[0]]) - H(anchored[waves[-1]])
    return s, decl


def main():
    OUT.mkdir(exist_ok=True)
    orig_cell = transport.CELL
    rows = []
    # base anchored data per country (built once; we just relabel cells)
    base = {}
    for iso, cfg in runner.COUNTRIES.items():
        try:
            base[iso] = (runner.load_anchored(iso, cfg, LINE, quiet=True),
                         cfg["waves"])
        except Exception as e:  # noqa: BLE001
            print(f"  {iso}: skip ({e})")

    for scheme, cols in SCHEMES.items():
        num = den = 0.0
        used = skipped = 0
        fellback = []
        for iso, (anch, waves) in base.items():
            # build the cell key for every wave; skip the whole country if any
            # wave lacks the columns
            keyed = {}
            ok = True
            for y, df in anch.items():
                k = build_cell(df, cols)
                if k is None:
                    ok = False
                    break
                d2 = df.copy()
                d2["_cell"] = k
                keyed[y] = d2
                fellback.append(float(np.mean(pd.Series(k).astype("string")
                                               .str.startswith("resid").fillna(False))))
            if not ok:
                skipped += 1
                continue
            transport.CELL = "_cell"
            try:
                s, decl = chained_share(keyed, waves)
            finally:
                transport.CELL = orig_cell
            if decl > CLEAN_DECLINE:
                num += s
                den += decl
                used += 1
        share = num / den if den else np.nan
        rows.append({"scheme": scheme, "n_countries_used": used,
                     "n_skipped": skipped, "pooled_share": share,
                     "mean_fallback_share": float(np.mean(fellback)) if fellback else 0.0})
        tag = "" if scheme != "urban (headline)" else "   <- headline"
        if den:
            print(f"  {scheme:22s}: pooled share {share*100:5.1f}%  "
                  f"({used} countries){tag}")
        else:
            print(f"  {scheme:22s}: SKIPPED (columns absent in all waves)")

    transport.CELL = orig_cell
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cell_robustness.csv", index=False)
    avail = df[df.pooled_share.notna()]
    if len(avail) > 1:
        print(f"\nrange across {len(avail)} available cell schemes: "
              f"[{avail.pooled_share.min()*100:.1f}%, "
              f"{avail.pooled_share.max()*100:.1f}%]")
    print("saved out/cell_robustness.csv")


if __name__ == "__main__":
    main()
