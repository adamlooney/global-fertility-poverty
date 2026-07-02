# Replication package: "Smaller Families and the Fall in Global Absolute Poverty"

Adam Looney (University of Utah and the Brookings Institution)

Paper: https://www.adamlooney.com/working-papers/ · Landing page: https://www.adamlooney.com/data/global-fertility/


This repository contains all code that constructs the World Bank PIP series,
ingests and harmonizes each household survey, runs the rank-preserving children
transport and the Datt–Ravallion decomposition, builds the census-calibrated model
layer, and generates **every table, figure, and number** in the paper. No number in
the manuscript is hand-typed: the LaTeX reads macros from `figures/numbers.tex`,
which is written by `code/11_make_paper_outputs.py` from `out/*.csv`.

## Environment

- Python 3.13 (Anaconda). Packages: `numpy`, `pandas`, `pyarrow`, `scipy`,
  `matplotlib`, `dbfread` (Mexico DBF waves).
- LaTeX (any TeX distribution) to compile `main.tex` (+ `\subfile{appendix}`).

## Data availability and redistribution

`data/` is **git-ignored** and never committed. The analysis uses publicly released
or licensed household-survey microdata that cannot be redistributed here. To obtain
each source:

- **Download scripts** (where a public API/portal exists): `code/00_pip_api.py`
  (PIP), `code/01_un_household.py`, `code/02_dhs_api.py`, and `code/d0_manifest.py`
  … `code/d11_nss68_fix.py` (PIP full pull, WPP, DHS bulk, country portals).
- **Manual steps** (logins, licensed requests, browser click-throughs):
  `logs/data_manual_steps.md`.
- **Licensed-request email drafts** (Pakistan 1990s, Ethiopia HICES, Vietnam VLSS,
  etc.): `logs/data_request_emails.md`.
- Harmonized variable definitions: `docs/variable_dictionary.md`.

International poverty statistics are from the World Bank Poverty and Inequality
Platform (PIP), vintage retrieved 2026-06-10 (incorporates the September 2025 PIP
update); census children-per-household margins are from IPUMS-International.

## Pipeline run order

```
# 1. Acquire + harmonize (per country; writes data/clean/hh_{iso}_{year}.parquet)
python code/00_pip_api.py
python code/01_ingest_{iso3}.py        # one per country; schema = variable_dictionary.md

# 1b. (optional) schema-enrichment re-ingest, headline-safe via the base-7 gate:
python code/d12_base7_gate.py snapshot mex ind idn   # before re-ingesting
python code/01_ingest_{mex,ind,idn}.py               # re-run; adds n_kids_0_14 etc.
python code/d12_base7_gate.py check    mex ind idn   # exit 1 if base schema drifted

# 2. Core analysis (writes out/*.csv)
python code/03_run_phase1.py           # transport, chaining, Manski bounds, dr_family
python code/03b_coverage.py            # master coverage table (coverage_table.csv)
python code/04_robustness.py           # scales/offsets/copula + offset_curve.csv (lambda grid)
python code/05_aggregate.py            # global counts; global_range.csv cols (i),(ii)
python code/07_gradient.py             # gradient + continuous-slope diagnostics
python code/08_xyz.py                  # X/Y/Z + person-count contributions
python code/09_extint.py               # extensive vs intensive (telescopes; no Shapley)
python code/10_model_refresh.py        # model layer, validation, point + jackknife band
python code/12_heterogeneity.py        # 3-factor approximation + groups
python code/13_projection.py           # mechanical 2030 projection
python code/15_cell_robustness.py      # alternative transport cells (point 9)
python code/16_childdef_robustness.py  # alternative child definitions (point 10; needs re-ingest)
python code/17_concept_break.py        # income-vs-consumption immateriality check (China/Peru legs + pools)
python code/14_uncertainty.py          # bootstrap + identification + model-layer intervals (point 12)

# 2b. Census extension (IPUMS-International; appendix "Flavor B")
python code/05_ipums_hh.py             # process IPUMS extract -> data/clean/ipums/ per-census hh
python code/p4_ipums_trends.py         # BGD/VNM census fertility-decline figure
python code/18_flavorB.py              # cross-country-borrowing transport for BGD + VNM

# 3. Build the paper (writes Overleaf figures/numbers.tex + tables + figs)
python code/11_make_paper_outputs.py
```

`code/11_make_paper_outputs.py` has a manifest gate: required inputs abort with a
clear message if missing; optional inputs (new robustness CSVs) warn-and-skip, so a
partial pipeline still rebuilds the existing paper.

## Reproducibility conventions

- Fixed seed `12345` for all tiebreakers; bootstrap replicate `b` uses `12345+b`.
- Every wave is anchored to the official PIP headcount; rescale factors above 15%
  are flagged.
- Each run emits a validation block (PIP match, weighted population vs UN WPP,
  children-per-household vs DHS, forward-leg childless leakage, extensive+intensive
  telescoping).
- The re-ingest preserves the base 7-column schema bit-for-bit (diff gate); enriched
  columns are added as new, NULL-where-unavailable fields and never drop households
  (`dropna(subset=<base 7>)`).
