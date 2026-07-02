"""16_childdef_robustness.py — point 10: sensitivity of the family-size share to
the definition of a "child."

The headline transports children aged 0-17. This reruns the chained, pooled share
under alternative child definitions carried by the enriched re-ingest, on the
countries whose surveys supply them (a prominent reference-country robustness, per
the plan). Each alternative only changes the TRANSPORTED margin: anchoring uses
household size (n_members), which is identical across definitions, so the poverty
levels and the PIP match are unchanged; only which members count as "children"
(and are therefore transported, with the rest held fixed) differs.

Definitions (run where the column exists):
  base_0_17   : n_kids (0-17)                       -- the headline
  kids_0_14   : n_kids_0_14 (0-14; excludes 15-17, the child-labor ages)
  own_kids    : n_own_kids (own children of head/spouse)
  momlinked   : n_kids_momlinked (children with a co-resident mother)
  excl_3gen   : n_kids but only in non-three-generation households
  has_prime   : n_kids but only where a prime-age adult is present

Output: out/childdef_robustness.csv.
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
CLEAN_DECLINE = 0.10


def remap(df, kids_col=None, restrict=None):
    """Return df with n_kids/n_adults set to the alternative definition.
    kids_col: column to use as the child count (n_members - it -> adults).
    restrict: bool array; households failing it keep zero transported kids
    (their children are treated as fixed adults -> excluded from the margin)."""
    out = df.copy()
    if kids_col is not None and kids_col in out.columns:
        k = out[kids_col].fillna(out.n_kids).to_numpy()
    else:
        k = out.n_kids.to_numpy()
    if restrict is not None:
        k = np.where(restrict, k, 0)
    out["n_kids"] = np.clip(k, 0, out.n_members.to_numpy()).astype(int)
    out["n_adults"] = (out.n_members - out.n_kids).clip(lower=0)
    return out


def chained_share(anch, waves):
    s = sum(transport.decompose(anch[y0], anch[y1], LINE)["d_sym"]
            for y0, y1 in zip(waves[:-1], waves[1:]))
    H = lambda d: float((d.weight * d.n_members * (d.welfare_pc < LINE)).sum()
                        / (d.weight * d.n_members).sum())
    return s, H(anch[waves[0]]) - H(anch[waves[-1]])


def definition(df):
    """Yield (name, mapped_df) for each child definition available in df."""
    yield "base_0_17", remap(df)
    if "n_kids_0_14" in df.columns and df.n_kids_0_14.notna().any():
        yield "kids_0_14", remap(df, "n_kids_0_14")
    if "n_own_kids" in df.columns and df.n_own_kids.notna().any():
        yield "own_kids", remap(df, "n_own_kids")
    if "n_kids_momlinked" in df.columns and df.n_kids_momlinked.notna().any():
        yield "momlinked", remap(df, "n_kids_momlinked")
    if "is_3gen" in df.columns and df.is_3gen.notna().any():
        yield "excl_3gen", remap(df, restrict=(df.is_3gen.fillna(0) == 0).to_numpy())
    if "has_prime_adult" in df.columns and df.has_prime_adult.notna().any():
        yield "has_prime", remap(df, restrict=(df.has_prime_adult.fillna(1) == 1).to_numpy())


def main():
    OUT.mkdir(exist_ok=True)
    base = {}
    for iso, cfg in runner.COUNTRIES.items():
        try:
            base[iso] = (runner.load_anchored(iso, cfg, LINE, quiet=True),
                         cfg["waves"])
        except Exception as e:  # noqa: BLE001
            print(f"  {iso}: skip ({e})")

    rows = []
    # collect, per country, the share under each available definition
    per_country = {}
    for iso, (anch, waves) in base.items():
        defs = dict(definition(anch[waves[0]]))   # names available for this country
        if set(defs) == {"base_0_17"}:
            continue                               # no enriched defs -> not informative
        shares = {}
        for name in defs:
            mapped = {y: dict(definition(df)).get(name, remap(df))
                      for y, df in anch.items()}
            s, decl = chained_share(mapped, waves)
            shares[name] = (s, decl)
        per_country[iso] = shares
        for name, (s, decl) in shares.items():
            rows.append({"iso3": iso, "definition": name, "d_sym": s,
                         "decline": decl,
                         "share": s / decl if decl > CLEAN_DECLINE else np.nan})

    # pooled share per definition over the countries that carry it
    defnames = sorted({r["definition"] for r in rows})
    pooled = []
    for name in defnames:
        sub = [r for r in rows if r["definition"] == name and r["decline"] > CLEAN_DECLINE]
        num = sum(r["d_sym"] for r in sub)
        den = sum(r["decline"] for r in sub)
        pooled.append({"definition": name, "n_countries": len(sub),
                       "pooled_share": num / den if den else np.nan})
        print(f"  {name:12s}: pooled share "
              f"{(num/den*100 if den else float('nan')):5.1f}%  ({len(sub)} countries)")

    pd.DataFrame(rows).to_csv(OUT / "childdef_robustness.csv", index=False)
    pd.DataFrame(pooled).to_csv(OUT / "childdef_pooled.csv", index=False)
    av = [p for p in pooled if p["pooled_share"] == p["pooled_share"]]
    if len(av) > 1:
        lo = min(p["pooled_share"] for p in av)
        hi = max(p["pooled_share"] for p in av)
        print(f"\nrange across {len(av)} child definitions: "
              f"[{lo*100:.1f}%, {hi*100:.1f}%]")
    print("saved out/childdef_robustness.csv + childdef_pooled.csv")


if __name__ == "__main__":
    main()
