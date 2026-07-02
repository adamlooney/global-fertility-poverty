"""Macro-safety check: every custom macro used in the paper must be defined in
numbers.tex (else the Overleaf compile fails on an undefined control sequence)."""
import re
from pathlib import Path

OVL = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend")
defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                         (OVL / "figures/numbers.tex").read_text(encoding="utf-8")))
txt = (OVL / "main.tex").read_text(encoding="utf-8") + \
      (OVL / "appendix.tex").read_text(encoding="utf-8")
used = set(re.findall(r"\\([a-zA-Z]+)", txt))

# our macros look like camelCase or carry known prefixes
PREF = ("share", "global", "unc", "cb", "fwd", "ipums", "official", "extendBack",
        "child", "mex", "dr", "poor", "abs", "nGrad", "nSlope", "nCount", "nChild",
        "nCell", "nMicro", "gradSlope", "pctPoor", "intShare", "extShare", "remaining")
cust = {u for u in used if re.search(r"[a-z][A-Z]", u) or u in defined
        or any(u.startswith(p) for p in PREF)}
BUILTIN = {"newcommand", "ifSubfilesClassLoaded", "IfFileExists", "addcontentsline",
           "includegraphics", "bibliographystyle", "renewcommand", "documentclass",
           "oddsidemargin", "textwidth", "headheight", "topmargin", "headsep",
           "textheight", "captionsetup", "pagenumbering", "setcounter", "subfile"}
undefined = sorted(u for u in cust if u not in defined and u not in BUILTIN)
print("USED-but-UNDEFINED custom macros (BREAK COMPILE):",
      undefined if undefined else "NONE")
print("defined-but-UNUSED (dead, harmless):",
      sorted(defined - set(re.findall(r"\\([a-zA-Z]+)", txt))))
# residual style checks
for tag, pat in [("\\emph", r"\\emph\b"), ("\\textit", r"\\textit\b")]:
    n = len(re.findall(pat, txt))
    print(f"{tag} occurrences: {n}")
print("'object' occurrences:", len(re.findall(r"\bobjects?\b", txt, re.I)))
