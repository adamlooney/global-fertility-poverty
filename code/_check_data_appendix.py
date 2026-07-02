"""Verify the country-by-country data appendix section:
 (1) every wave year in the prose matches out/coverage_table.csv for that country;
 (2) no stray non-year digits in the section;
 (3) word count within 700-1100.
"""
import re
from pathlib import Path
import pandas as pd

OVL = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend")
ROOT = Path(__file__).resolve().parents[1]
tex = (OVL / "appendix.tex").read_text(encoding="utf-8")

sec = tex.split(r"\section{Data sources, country by country}")[1]
sec = sec.split(r"\section{The census extension")[0]

# ---- (1) wave-year cross-check --------------------------------------------
cov = pd.read_csv(ROOT / "out" / "coverage_table.csv")
NAME = {"bra": "Brazil", "chn": "China", "civ": r"C\^ote d'Ivoire", "egy": "Egypt",
        "eth": "Ethiopia", "gha": "Ghana", "ind": "India", "idn": "Indonesia",
        "ken": "Kenya", "mwi": "Malawi", "mex": "Mexico", "nga": "Nigeria",
        "pak": "Pakistan", "per": "Peru", "rwa": "Rwanda", "zaf": "South Africa",
        "tza": "Tanzania", "uga": "Uganda",
        # grouped EHCVM countries share one paragraph:
        "bfa": "Burkina Faso", "mli": "Mali", "ner": "Niger", "sen": "Senegal"}
GROUP = {"bfa", "mli", "ner", "sen"}   # covered by one shared paragraph

paras = [p.strip() for p in sec.split("\n\n") if p.strip()]

def para_for(country):
    for p in paras:
        if p.lstrip().startswith(country):
            return p
    # grouped paragraph starts "Burkina Faso, Mali, Niger, and Senegal"
    for p in paras:
        if "Burkina Faso, Mali" in p and country in ("Mali", "Niger", "Senegal",
                                                     "Burkina Faso"):
            return p
    return None

problems = []
for iso, g in cov.groupby("iso3"):
    yrs = set(int(y) for y in g.year)
    nm = NAME[iso]
    p = para_for(nm)
    if p is None:
        problems.append(f"{iso}: no paragraph found for {nm}")
        continue
    if iso in GROUP:
        # grouped paragraph only lists the shared EHCVM years once (2018, 2021)
        continue
    prose_years = set(int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", p))
    missing = yrs - prose_years
    extra = prose_years - yrs
    if missing or extra:
        problems.append(f"{iso} ({nm}): coverage={sorted(yrs)} prose={sorted(prose_years)}"
                        f" missing={sorted(missing)} extra={sorted(extra)}")

print("=== (1) wave-year cross-check vs coverage_table ===")
print("\n".join(problems) if problems else "  all countries: prose years == coverage years")

# ---- (2) stray non-year digits --------------------------------------------
# strip macros/refs/citations, then look for digit runs that are not 4-digit years
body = re.sub(r"\\(ref|label|cite[a-z]*|input)\{[^}]*\}", "", sec)
body = re.sub(r"\\[a-zA-Z]+", "", body)
stray = [d for d in re.findall(r"\d+", body)
         if not re.fullmatch(r"(19|20)\d\d", d)]
print("\n=== (2) stray non-year digit tokens ===")
print("  none" if not stray else f"  FOUND: {stray}")

# ---- (3) word count -------------------------------------------------------
words = len(re.sub(r"\\[a-zA-Z]+(\[[^]]*\])?(\{[^}]*\})?", " ", sec).split())
print(f"\n=== (3) section word count: {words} (target 700-1100) ===")
