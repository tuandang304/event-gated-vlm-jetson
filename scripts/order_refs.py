"""Reorder \\bibitem entries of paper/v2/refs.tex by first citation in the compiled paper (Vancouver numbering).
   python scripts/order_refs.py paper_v2.aux paper/v2/refs.tex   (rerun pdflatex twice afterwards)"""
import re
import sys

aux, refs = sys.argv[1], sys.argv[2]
order = []
for line in open(aux):
    for k in re.findall(r"\\citation\{([^}]*)\}", line):
        for x in k.split(","):
            if x.strip() not in order:
                order.append(x.strip())
s = open(refs).read()
head, body = s.split(r"\begin{thebibliography}{99}", 1)
body, tail = body.split(r"\end{thebibliography}", 1)
items = {re.match(r"\\bibitem\{([^}]*)\}", b).group(1): b.strip() for b in re.split(r"(?=\\bibitem\{)", body) if b.strip()}
missing = [k for k in order if k not in items]
assert not missing, f"cited but not in refs: {missing}"
unused = [k for k in items if k not in order]
assert not unused, f"in refs but never cited: {unused}"
out = "\n\n".join(items[k] for k in order)
open(refs, "w").write(head + "\\begin{thebibliography}{99}\n\n" + out + "\n\n\\end{thebibliography}" + tail)
print(len(order), "references ordered")
