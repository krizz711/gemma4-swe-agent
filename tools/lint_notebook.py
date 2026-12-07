"""Static gate for generated notebooks: every name a cell uses must be defined by that cell or an earlier one.

Cell k is linted as the concatenation of cells 0..k (pyflakes), and only problems located inside cell k are
reported. This catches the class of bug that cost two GPU pilot runs (`np`, `re` used before any import).
Usage: python tools/lint_notebook.py research/nb_out/<name>.ipynb [...]   (exit 1 if anything is undefined)
"""
import json
import sys

from pyflakes import api, messages, reporter as rep

KAGGLE_GLOBALS = {"get_ipython", "display"}   # provided by the Jupyter kernel


class Collect(rep.Reporter):
    def __init__(self):
        super().__init__(None, None)
        self.items = []

    def flake(self, message):
        self.items.append(message)

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.items.append(("syntax", lineno, msg))

    def unexpectedError(self, filename, msg):
        self.items.append(("error", 0, msg))


bad_total = 0
for path in sys.argv[1:]:
    nb = json.load(open(path, encoding="utf-8"))
    cells = [c["source"] if isinstance(c["source"], str) else "".join(c["source"])
             for c in nb["cells"] if c["cell_type"] == "code"]
    problems = []
    declared = set()   # names a cell defines dynamically (exec) or only uses behind a globals() check
    for k, cell in enumerate(cells):
        for line in cell.splitlines():
            if "# lint: defines " in line:
                declared |= {n.split()[0] for n in line.split("# lint: defines ", 1)[1].split(",") if n.strip()}
        prefix = "\n".join(cells[:k])
        start = prefix.count("\n") + (1 if k else 0) + 1     # first line of cell k in the concatenation
        r = Collect()
        api.check(prefix + ("\n" if k else "") + cell, f"cell{k}", r)
        for m in r.items:
            if isinstance(m, tuple):
                problems.append((k, m[1] - start + 1, f"{m[0]}: {m[2]}"))
            elif isinstance(m, messages.UndefinedName) and m.lineno >= start and \
                    m.message_args[0] not in KAGGLE_GLOBALS | declared:
                problems.append((k, m.lineno - start + 1, f"undefined name {m.message_args[0]!r}"))
    first_line = lambda c: c.strip().splitlines()[0][:60] if c.strip() else ""
    for k, line, msg in problems:
        print(f"{path}: cell {k} ({first_line(cells[k])!r}) line {line}: {msg}")
    print(f"{path}: {len(cells)} code cells, {len(problems)} problems")
    bad_total += len(problems)
sys.exit(1 if bad_total else 0)
