# Manual data-acquisition steps — what Adam needs to do

**Date:** 2026-06-11. Companion to `PLAN.md` + `Downloads/data-acquisition-manifest.md`.
Everything scriptable has been scripted and downloaded (see "Already landed" at bottom).
Work this list top-to-bottom; the early items have lead times, so fire them off first.

---

## 1. DHS microdata (PRIORITY 1 — approval lead time ~1-3 days)

1. Register at https://dhsprogram.com → "Register" → create account.
2. Once logged in: "Datasets" → "Request Access" → create a **project**:
   - Title: e.g. "Family size and global poverty measurement"
   - Description boilerplate: *"Research on the relationship between household
     size/composition and measured per-capita consumption poverty across developing
     countries, 1985-present. Household rosters and fertility histories will be used to
     construct children-per-household distributions by wealth."*
   - Select **ALL countries** (you want every Standard DHS).
3. When the approval email arrives: log in → "Download Datasets" → **Download Manager**:
   - Survey type: **Standard DHS** (skip MIS, AIS, SPA)
   - File format: **Stata**
   - Recodes: **HR** (household), **PR** (member/roster), **IR** (women)
   - Queue everything in one batch download.
4. Land zips in `data/raw/_zips/dhs/`, unzip to `data/raw/dhs/{CC}{VV}/` (e.g. `ET71/`).
   Then tell Claude Code to hash + manifest them (`python code/d0_manifest.py ...` is
   automated — just say "manifest the DHS landing").

## 2. World Bank Microdata Library (PRIORITY 1 — Ethiopia/Nigeria public now; requests have lead times)

1. Create account: https://microdata.worldbank.org → Register (instant).
2. **Public downloads (do these the same day, ~30 min of clicking):**
   - Search "Household Income, Consumption and Expenditure Survey 1999-2000 SHIP" →
     catalog **1068** → Get Microdata → accept terms → download. Same for **1069**
     (2004-05). → `data/raw/eth/ship1999/`, `ship2004/`.
   - Search "Ethiopia Socioeconomic Survey" → ESS 2011/12, 2013/14, 2015/16, 2018/19,
     2021/22 → download each. → `data/raw/eth/ess{yr}/`.
   - Search "Nigeria General Household Survey, Panel" → 2010/11, 2012/13, 2015/16,
     2018/19, 2023/24; and "Nigeria Living Standards Survey 2018-19" (+2022-23 if
     listed). → `data/raw/nga/`.
3. **Licensed requests (submit now, integrate when granted — weeks):**
   - **Bangladesh HIES 2000/2005/2010/2016/2022**: also try the BBS NADA portal directly
     (data.bbs.gov.bd/index.php/catalog → register → request). Purpose boilerplate as in §1.
   - **Vietnam VHLSS 2002-2010 + VLSS 1992-93/1997-98**: search "Vietnam Household Living
     Standards Survey" → catalog 2306 (2002), 2370 (2004), 2350 (2006) → "Get Microdata".
     Where it routes to GSO conditions, use the email in §6.
4. While logged in, browse the **SHIP collection** (harmonized African surveys) and note
   which Ghana/Tanzania/Uganda/Senegal/Malawi files are public — cheap Phase 2 additions.

## 3. ICPSR — CHIP China early waves (PRIORITY 2)

1. https://icpsr.umich.edu → Log In → "Sign in with your institution" → **University of
   Utah** SSO.
2. Search "Chinese Household Income Project". Download **Stata + codebooks** for:
   - CHIP **1988**, **1995**, **2002** (urban AND rural files — rural is where poverty is).
3. → `data/raw/chn/chip1988/` etc. (CHIP 2013/2018 via ciidbnu.org application — optional,
   lower priority; China's poverty story is mostly pre-2013.)

## 4. RAND IFLS — Indonesia (PRIORITY 2)

1. rand.org → search "IFLS" → "Obtain the Data" → register, sign the online DUA (instant).
2. Download waves **1993 (IFLS1), 2000 (IFLS3), 2007 (IFLS4), 2014 (IFLS5)** — the
   household books with the consumption module + roster. → `data/raw/idn/ifls{wave}/`.

## 5. DataFirst — South Africa (PRIORITY 3)

1. datafirst.uct.ac.za → Data Portal → register (instant).
2. Download: **PSLSD 1993** and **Living Conditions Survey 2014/15** (MVW); optionally
   IES 2005/06, 2010/11, NIDS w5. → `data/raw/zaf/`.

## 6. Vietnam GSO email — CLOSED 2026-06-30: DECLINED (dead end)

**RESOLVED: GSO/NSO declined the microdata request.** Vietnam consumption microdata is
not obtainable (VLSS/VHLSS unit records are not released to foreign researchers; WB
catalog links are dead; GSO quotes per-dataset fees and did not grant access). Vietnam
stays **census-fertility-only** (IPUMS-I VNM 1989/1999/2009/2019 for the fertility panel
+ extend-back idea #2A); it is NOT in the consumption-transport country set. Do not
re-request. Original draft kept below for the record.

Send to **hoptacquocte@gso.gov.vn** (cc nothing; one page):

> Subject: Request for VLSS/VHLSS microdata for academic research
>
> Dear GSO International Cooperation Department,
>
> I am an economist at the University of Utah / Brookings Institution researching how
> household size relates to measured per-capita consumption poverty across developing
> countries. I would like to request access to the unit-record microdata for: VLSS
> 1992-93, VLSS 1997-98, and VHLSS 2002, 2004, 2006, 2008, 2010 (household roster and
> consumption modules). The data will be used solely for academic research, stored
> securely, and no attempt will be made to identify individuals. I am happy to sign any
> required agreements and provide institutional documentation.
>
> Thank you for your consideration.

If no reply in ~3 weeks, Vietnam stays in the Phase 3 model layer — already planned for.

## 7. Ethiopia HCES missing rounds (2010-11, 2015-16)

statsethiopia.gov.et → data request (the IHSN catalog pages route there). May carry a
cost-recovery fee. Worth one email; ESS waves (via §2) already give 2011-2022 coverage.

## 8. Mexico ENIGH pre-2008 (10 minutes of browser clicking)

inegi.org.mx → Programas → ENIGH → **series históricas/tradicional** → microdatos for
**1984** and **1996** (the SPA pages expose the zips; the filenames aren't at stable
URLs so scripting failed). Save zips to `data/raw/_zips/mex/`, then tell Claude Code to
land + manifest them. (1989 optional substitute for 1984.)

## 9. Already landed (nothing to do — listed so you know it's done)

| Source | What | Where |
|---|---|---|
| PIP API | all countries × 4 lines, survey + lined-up + aggregates + aux, dated, version-pinned | `data/external/pip/` |
| UN DESA | Household Size & Composition 2022 workbook | `data/external/undesa/` |
| UN WPP 2024 | total pop, pop by single age, abridged life tables (bulk CSVs) | `data/external/wpp/` |
| DHS indicator API | TFR by wealth quintile, mean hh members, mean CEB, indicator catalog | `data/external/dhs_api/` |
| **India MoSPI** | **NSS 38/43/50/61/68 + HCES 2022-23 & 2023-24 — scripted via your API key** (CSV + Stata data + all layout docs; NSS 55 skipped deliberately) | `data/raw/ind/` + `_zips/ind/` |
| Mexico ENIGH | 2008 (NCV concil-2010), 2016, 2024 — concentradohogar/poblacion/hogares | `data/raw/mex/` |
| Peru ENAHO | 2004, 2010, 2016, 2023 — modules 34 + 02, Stata | `data/raw/per/` |
| Brazil IBGE | PNAD 1981, 1990, 2001 (reweighted), 2014 + PNADC 2023 v1 + dictionaries | `data/raw/bra/` |
| Pakistan PBS | HIES 2004-05, 2010-11, 2015-16, 2018-19, 2024-25 (Stata) — all free direct | `data/raw/pak/` |

Every landed file has a SHA-256 row in `data/manifest.csv`. Licensed data stays out of
git (`data/` is gitignored). MOSPI key lives in `config/secrets.env` (gitignored).

## 10. Targeted backfill — 1990-node + latest-wave sitting (added 2026-06-12)

Scope rule: these fill the ≈1990 and latest chaining nodes ONLY (see PLAN.md "Window,
coverage clock & targeted backfill"). Ranked by coverage-clock miss × 1990-poor weight.
**Fire the licensed requests (10a) first — they have lead times; the public clicks
(10b) are one sitting.**

> **URLs below verified by web search 2026-06-12.**

### 10a. World Bank Microdata Library — one login, one sitting

https://microdata.worldbank.org (account exists). Each page → "Get Microdata" tab;
some are direct downloads, some licensed requests (purpose boilerplate as §1) —
submit any request forms the same day, lead times run days-weeks.

1. **Pakistan PIHS 1991** — https://microdata.worldbank.org/index.php/catalog/543
   (PIP's own 1990s source; LSMS).
2. **Vietnam VLSS 1992-93** — https://microdata.worldbank.org/index.php/catalog/1910
   and **VLSS 1997-98** — https://microdata.worldbank.org/index.php/catalog/2694
   (reverses the GSO-purchase decline for the 1990s only).
3. **Peru ENNIV 1985** — https://microdata.worldbank.org/index.php/catalog/597 ·
   **1991** — https://microdata.worldbank.org/index.php/catalog/618 ·
   **1994** — https://microdata.worldbank.org/index.php/catalog/617
   (different survey from ENAHO — flag the comparability break at ingest).
4. **Côte d'Ivoire CILSS/EPAM 1985-86** — https://microdata.worldbank.org/index.php/catalog/83 ·
   **1986-87** — /catalog/84 · **1987-88** — /catalog/85 (wave 4 1988-89: search
   "Enquête Permanente Auprès des Ménages 1988"). Extends CIV 3yr → 35yr window.
5. **Ghana GLSS1 1987-88** — https://microdata.worldbank.org/index.php/catalog/2313 ·
   **GLSS2 1988-89** — /catalog/2314 · **GLSS3 1991-92** — /catalog/2315 (routes to
   GSS NADA) — **and grab the SHIP-harmonized GLSS3** —
   https://microdata.worldbank.org/index.php/catalog/1066 — which has the constructed
   welfare aggregate (our GSS NADA copy had community modules only).
6. **Malawi IHS1 1997-98 — DROPPED (2026-06-12).** Not on WB Microdata (WB copy
   internal-only per IHSN); AfDB portal 403s all access; no working NSO NADA.
   Only remaining route is an email to NSO (info@nsomalawi.mw) — not worth it:
   the 2004-2019 chain already tells the complete stalled-transition story.
7. **Uganda IHS 1992-93 — EMAIL-ONLY (2026-06-12).** Not on WB Microdata. The
   UBOS catalog lives at https://microdata.ubos.org:7070/index.php/catalog/
   (nonstandard port — plain links 404), BUT UBOS releases only 10% public
   samples (~1,000 hh for IHS 1992 — too thin for transport); full microdata =
   email ubos@ubos.org with a variable list. Send only if emailing them anyway
   (same email can ask for **UNHS 2005-06**, item 12). Fallback: IPUMS Uganda
   censuses 1991/2002/2014 carry the early composition margin.

### 10b. National portals (accounts exist)

8. **Nigeria NBS NADA** — **NLSS 2022-23**:
   https://microdata.nigerianstat.gov.ng/index.php/catalog/168 (unlocks GHS-W5 era +
   PIP 2022 anchor). While logged in, search "National Consumer Survey" for **NCS
   1992-93 / 1996-97** (IHSN confirms 1996 = https://catalog.ihsn.org/catalog/3323).
9. **Kenya KNBS NADA** — **WMS1 1992**:
   https://statistics.knbs.or.ke/nada/index.php/catalog/110 · **WMS2 1994**:
   /catalog/49 · **WMS3 1997**: /catalog/40 · **KCHS 2020+**: /catalog/36 (then
   search "KCHS" for 2021/22 — PIP's 2021 Kenya point).
10. **South Africa DataFirst** — **LCS 2014-15**:
    https://www.datafirst.uct.ac.za/dataportal/index.php/catalog/608 — download
    `lcs-2014-2015-persons-final-v1` (we hold only the total file; persons file
    unlocks the 2014 wave). **IES 2022-23**:
    https://www.datafirst.uct.ac.za/dataportal/index.php/catalog/1116 (released;
    v1.2; gives ZAF a 2022 wave — PIP 2022 row exists).
11. **Philippines PSADA** — https://psada.psa.gov.ph/catalog/FIES/about — check which
    PUFs carry household-member AGES before downloading (2023 = /catalog/318 has
    none; 1985/91 do): FIES 2003 = /catalog/43, 2009 = /catalog/39, 2021 =
    /catalog/317, plus 1997/2000/2006/2012/2015/2018 via the collection page.
    Restricted PUFs need a Data Product Agreement to info@psa.gov.ph.
12. **Uganda UBOS** — **UNHS 2005-06** (consumption aggregate for the on-disk 2005
    baseline): IHSN https://catalog.ihsn.org/index.php/catalog/2348 routes to the
    UBOS microdata portal.
13. **Tanzania NBS** — https://microdata.nbs.go.tz — **HBS 2000-01 = /index.php/catalog/16**
    (a LABELED version; our on-disk HBS 2000 is unlabeled SPSS EXPORT — this likely
    rescues the wave). HBS 1991-92 is NOT catalogued — request via the portal
    contact form (long shot).

### 10c. Requests / emails (fire same day, lead times)

14. **Pakistan HIES 1996-97 + PIHS/HIES 1998-99** — NOT on WB Microdata. PBS:
    https://www.pbs.gov.pk/hies/ (the 2004+ waves were free here; if the 1990s
    rounds aren't listed, use the PBS microdata-request route on the same site).
15. **Ethiopia HICES 1995-96** — IHSN https://catalog.ihsn.org/catalog/3600
    (ETH_1995_HICES) routes to ESS/CSA: statsethiopia.gov.et request (§7 boilerplate).
16. **Cambodia CSES 1997** — add to the pending NIS application batch.
17. **Indonesia SUSENAS post-2014** — one email to Utah/Brookings librarians asking
    whether either licenses SUSENAS (RAND IFLS ended 2014). If no, Indonesia
    post-2014 stays model-layer — already acceptable.

Landing convention unchanged: zips → `data/raw/_zips/{iso3}/`, unzipped →
`data/raw/{iso3}/{survey}{year}/`, then tell Claude Code to manifest the landing.

## Registration summary (one sitting, ~45 min total)

| Portal | Time | Blocking what |
|---|---|---|
| dhsprogram.com project | 10 min + 1-3 day approval | all DHS rosters (Phase 1-3 gradients) |
| microdata.worldbank.org | 5 min, instant | Ethiopia + Nigeria today; BGD/VNM requests |
| ICPSR via Utah SSO | 5 min | CHIP China |
| RAND | 10 min | IFLS Indonesia |
| DataFirst | 5 min | South Africa |
| GSO email | 5 min | Vietnam (long shot) |
| IPUMS International (optional) | 5 min | backup roster source for census-based checks |

---

## 12. IPUMS-International supplementary extract — Côte d'Ivoire + Nigeria (added 2026-06-29)

RESOLVED 2026-06-29 — **IPUMS coverage is COMPLETE; nothing to pull.** Verified against the
live IPUMS-I Select-Samples catalog (the country list Adam pasted):
- **Côte d'Ivoire** (1988, 1998) WAS in the pull but mislabeled `C384` (UN 384 was absent from
  the UN->ISO3 map in `05_ipums_hh.py`, so it + Benin/St.Lucia/South Sudan were dropped as
  unmapped `C####`). Map fixed; `mother_marg_c384_*` relabeled to `civ`.
- **Nigeria, India, Niger are NOT in IPUMS-I at all** — nothing to pull. (An earlier web lookup
  wrongly claimed a Nigeria 2006-2011 sample; the catalog has no Nigeria.)
- **China** is 1982/1990/2000 only (no 2005). Every other analysis country has its full
  available series. A few individual-level samples (MEX 1960, KEN 1979, PAK 1981) are present
  but unusable (`hh_grouping_ok=0`, no household structure) — not a gap.

NOT addable / not worth chasing (verified): **China has NO post-2000 IPUMS sample** (only
1982/1990/2000 — so "China 2005" cannot be added); **Niger** is not in IPUMS-I; **India** in
IPUMS-I is just the NSS employment rounds we already ingest natively (no new info). Everything
else we use (IDN, BGD, PAK, VNM, ETH, EGY, ...) has the complete IPUMS-I series.

Steps:
1. international.ipums.org → log in → build a NEW (small) extract.
2. Samples: Côte d'Ivoire 1988 + 1998; Nigeria 2006-11 (all available household-survey years).
3. Variables: AGE, SEX, MOMLOC, POPLOC, RELATE, PERNUM, PERWT, HHWT, SERIAL, URBAN, CHBORN
   (same set the pipeline reads; extra variables are harmless).
4. Download the gzipped .dta to Downloads and tell Claude Code. It runs the fast `_dta_fast`
   reader on the small file and merges into `out/ipums_fertility_panel.csv` +
   `data/clean/ipums/mother_marg_{civ,nga}_*.parquet` — no need to re-run the 41GB pass.

Value: closes the two coverage holes so Côte d'Ivoire and Nigeria get census fertility (the
extend-back / trajectory dashed lines). Both are low-fertility-share / rising-poverty control-type
countries, so this is completeness, not a headline mover.
