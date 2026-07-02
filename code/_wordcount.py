"""Rough main-text word count (intro through implications), stripping LaTeX."""
import re
from pathlib import Path

OVL = Path("C:/Users/adaml/Dropbox/Apps/Overleaf/Global Fertility Dividend")
t = (OVL / "main.tex").read_text(encoding="utf-8")
body = t.split(r"\section{Introduction}")[1].split(r"\section*{Data Availability")[0]
body = re.sub(r"%.*", "", body)
body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", body, flags=re.S)
body = re.sub(r"\\begin\{align\}.*?\\end\{align\}", "", body, flags=re.S)
body = re.sub(r"\\footnote\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", "", body)
body = re.sub(r"\\[a-zA-Z]+(\[[^]]*\])?(\{[^}]*\})?", " ", body)
print("main text words (intro through implications, excl. footnotes):",
      len(body.split()))
