r"""_check_paper.py — compile-safety lint for the Overleaf paper (no LaTeX needed).
Checks: (1) every custom \macro used in main/appendix/figures resolves to a
\newcommand in numbers.tex or a \providecommand fallback in main.tex; (2) every
\ref has a \label somewhere; (3) every \cite key is in ref.bib; (4) exhibit count.
"""
import re
from pathlib import Path

P = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend")
main = (P / "main.tex").read_text(encoding="utf-8")
appx = (P / "appendix.tex").read_text(encoding="utf-8")
nums = (P / "figures" / "numbers.tex").read_text(encoding="utf-8")
figs = {f.name: f.read_text(encoding="utf-8") for f in (P / "figures").glob("*.tex")}
bib = (P / "ref.bib").read_text(encoding="utf-8")

body = main + "\n" + appx + "\n" + "\n".join(figs.values())

# ---- 1. macros -----------------------------------------------------------
defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", nums))
provided = set(re.findall(r"\\providecommand\{\\([A-Za-z]+)\}", main))
# standard LaTeX / package commands to ignore
STD = set("""begin end section subsection label ref cite citep citet input
includegraphics caption emph textbf textit thanks title author date maketitle
documentclass usepackage newcommand providecommand item footnote bibliographystyle
bibliography subfile appendix clearpage vspace noindent textwidth centering
toprule midrule bottomrule cmidrule multicolumn url frac sum mathbf mathrm notag
quad qquad text left right big Big setcounter renewcommand arabic thepage addcontentsline
singlespacing doublespacing pagenumbering hline IfFileExists ifSubfilesClassLoaded
hspace par smallskip medskip bigskip footnotesize small large Large normalsize
times geq leq cdot ldots dots mathbf hat bar tilde varphi phi rho nu kappa lambda
theta tau Phi mathbf""".split())

used = set(re.findall(r"\\([A-Za-z]+)", body))
custom_used = {m for m in used if m not in STD and (m in defined or m in provided
              or re.match(r"^(share|global|unc|grad|cb|fwd|child|dr|flavB|cell|n[A-Z]"
                          r"|mex|china|poor|pct|int|ext|remaining|rankCopula)", m))}
unresolved = sorted(m for m in custom_used if m not in defined and m not in provided)
print("defined macros in numbers.tex :", len(defined))
print("providecommand fallbacks      :", len(provided))
print("UNRESOLVED macros (used, not defined/provided):", unresolved)

# ---- 2. refs vs labels ---------------------------------------------------
labels = set(re.findall(r"\\label\{([^}]+)\}", body))
refs = set(re.findall(r"\\ref\{([^}]+)\}", body))
print("refs with no label            :", sorted(refs - labels))

# ---- 3. cites vs bib -----------------------------------------------------
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
citekeys = set()
for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", body):
    citekeys |= {k.strip() for k in m.split(",")}
print("cites missing from bib        :", sorted(citekeys - bibkeys))

# ---- 4. exhibit count (main text only) -----------------------------------
mfigs = len(re.findall(r"\\includegraphics", main))
minputs = re.findall(r"\\input\{figures/(tab_[a-z]+)\}", main)
print(f"main-text exhibits            : {mfigs} figures + {len(minputs)} input-tables {minputs}")
