#!/usr/bin/env python3
"""Static checks of the paper source where no TeX is installed: environments and braces balance, every \\ref has a
\\label, every \\cite key is in refs.bib, figures exist, custom macros are defined, no non-ASCII characters, and every
bibliography entry has author, title and year. Not a substitute for compiling. Exit 1 on any problem.
Usage: python scripts/report/check_latex.py [docs/report/paper]
"""

from pathlib import Path
import re
import sys


def check(folder):
    folder = Path(folder)
    body = re.sub(r"(?<!\\)%.*", "", (folder / "main.tex").read_text())
    bib = (folder / "refs.bib").read_text()
    problems, stack, depth = [], [], 0
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
        if m.group(1) == "begin":
            stack.append(m.group(2))
        elif not stack or stack.pop() != m.group(2):
            problems.append(f"unbalanced \\end{{{m.group(2)}}}")
    if stack:
        problems.append(f"unclosed environments: {stack}")
    for ch in re.sub(r"\\[{}]", "", body):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append("a brace closes before it opens")
            break
    if depth > 0:
        problems.append(f"{depth} unclosed brace(s)")
    labels = set(re.findall(r"\\label\{([^}]+)\}", body))
    problems += [f"undefined \\ref{{{r}}}" for r in re.findall(r"\\ref\{([^}]+)\}", body) if r not in labels]
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}", body) for k in group.split(",")}
    problems += [f"\\cite{{{k}}} is not in refs.bib" for k in sorted(cited - keys)]
    problems += [f"missing figure {f}" for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
                 if not (folder / "figures" / f).is_file()]
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", body))
    problems += [f"macro \\{m} is used but not defined" for m in {"rb", "labelsets", "todo"} - defined
                 if re.search(rf"\\{m}\b", body)]
    nonascii = sorted({c for c in body if ord(c) > 127})
    if nonascii:
        problems.append(f"non-ASCII characters: {nonascii}")
    for kind, key, fields in re.findall(r"@(\w+)\{([^,]+),(.*?)\n\}", bib, re.S):
        for name in ("author", "title", "year") + (("booktitle",) if kind == "inproceedings" else ()):
            if not re.search(rf"^\s*{name}\s*=", fields, re.M):
                problems.append(f"{key}: no {name}")
    todos = len(re.findall(r"\\todo\{", body))
    return problems, sorted(keys - cited), todos


if __name__ == "__main__":
    problems, uncited, todos = check(sys.argv[1] if len(sys.argv) > 1 else "docs/report/paper")
    print("problems:", problems or "none")
    print("bibliography entries never cited:", uncited or "none")
    print("\\todo markers left:", todos)
    raise SystemExit(1 if problems else 0)
