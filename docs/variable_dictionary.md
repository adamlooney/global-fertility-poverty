# Harmonized variable dictionary

Every `code/01_ingest_{iso3}.py` writes one row per household to
`data/clean/hh_{iso}_{year}.parquet`. The transport engine
(`code/02_transport.py`) reads only the **base schema**; the **enriched columns**
(added in the schema-enrichment re-ingest) support the alternative-cell and
alternative-child-definition robustness and are NULL where a survey lacks them.

## Base schema (required; bit-identical across re-ingests)

| Column      | Type  | Definition |
|-------------|-------|------------|
| `hhid`      | str   | Household identifier (unique within wave). |
| `weight`    | float | Household sampling weight. |
| `n_kids`    | int   | Children aged 0–17 in the household roster. |
| `n_adults`  | int   | Adults (18+); `n_members − n_kids`. |
| `n_members` | int   | Household size; `n_kids + n_adults` exactly. |
| `welfare`   | float | Household total consumption or income (native units; concept per PIP metadata). Rescaled to \$/day 2021-PPP line units by `pip_anchor`. |
| `urban`     | int   | 1 = urban, 0 = rural. |

Poverty is evaluated person-weighted (`weight × n_members`) on per-capita welfare
`welfare / n_members` at the PIP-anchored line. Welfare concept (consumption /
income / mixed) is read from PIP survey metadata per country and never assumed.

## Enriched columns (best-effort; NULL where the survey lacks them)

| Column            | Type  | Definition / use |
|-------------------|-------|------------------|
| `head_age`        | int   | Age of household head — cell variant `urban × head-age-group`. |
| `head_sex`        | int   | Sex of head (1 = male) — cell variant `urban × head-sex`. |
| `head_educ_band`  | int   | Coarse education band of head — cell variant `urban × head-education`. |
| `region`          | str   | Sub-national region — cell variant `urban × region`. |
| `n_kids_0_14`     | int   | Children aged 0–14 (age-cut robustness; child-labor caveat). |
| `n_own_kids`      | int   | Own children of head/spouse (own-children definition). |
| `n_kids_momlinked`| int   | Children linked to a co-resident mother (mother-linked definition). |
| `is_3gen`         | int   | 1 if a three-generation/extended household (exclusion robustness). |
| `has_prime_adult` | int   | 1 if any adult aged 25–59 present (exclusion robustness). |
| `n_women_1549`    | int   | Women of reproductive age 15–49 (restricted-sample robustness). |
| `psu`, `strata`   | mixed | Primary sampling unit / stratum — clustered bootstrap SEs where present (else a DEFF inflation is applied and disclosed). |

## Feasibility notes

- Surveys that ship only age-band counts (e.g. several FIES waves, some Sahel and
  aggregate-only files) populate `n_kids`/`n_kids_0_14` but not the roster-derived
  relationship columns (`n_own_kids`, `n_kids_momlinked`, `is_3gen`).
- Relationship-to-head and sub-national `region` are not uniformly harmonizable;
  the affected robustness variant simply runs on the subset of countries that carry
  the field, recorded in each ingest's enrichment-coverage flag.
- The base schema is verified bit-identical to the pre-enrichment parquets by a diff
  gate, so the headline results are unaffected by enrichment.
