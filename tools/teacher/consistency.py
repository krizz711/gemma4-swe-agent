"""Does a model's next tool call do the same thing as the teacher's? Used by the stage-B reasoning notebook (inlined
there) and tested locally (tools/teacher/test_consistency.py). Pure stdlib.

A thought is labelled `natural` only when the call it led to matches the teacher's call closely enough that the
thought also describes the stored (teacher) call. So every kind compares its arguments, and anything unknown FAILS
CLOSED (a non-match only sends the step to the hinted path, where the exact call is shown):
  search        the teacher's main pattern (its longest identifier) appears in the model's command AND both search
                the same scope (path arguments; `.`, `./` and no path all mean the whole repository)
  read          same file, both read a line range, ranges overlap by at least half of the teacher's range
                (a whole-file read is NOT the same action as a range read: its thought describes a different call)
  edit          same file, overlapping range (5 lines slack), new text similar (difflib ratio >= 0.6)
  script_write  same script path and content similar (ratio >= 0.6)
  script_run    same script path and the same arguments
  compile       same set of target files
  diff          a working-tree `git diff` with the same path targets (status / --stat / --name-only excluded)
  submit        always (no arguments)
  other         never
"""
from __future__ import annotations

import difflib
import json
import re

SEARCH = re.compile(r"(^|[\s|;&(])(git grep|grep|rg|find|ls)\b")
READ_NL = re.compile(r"\bnl -ba\s+(\S+)\s*\|\s*sed -n\s+['\"]?(\d+),(\d+)p")
READ_SED = re.compile(r"\bsed -n\s+['\"]?(\d+),(\d+)p['\"]?\s+(\S+)")
READ_CAT = re.compile(r"(?:^|[\s;&|(])(?:cat|head|tail|nl)\s+(?:-\S+\s+)*(\S+\.\w+)\b")
SCRIPT_WRITE = re.compile(r"cat\s*>\s*(/tmp/\S+\.py)\s*<<\s*'?(\w+)'?\n(.*)\n\2\s*$", re.S)
SCRIPT_RUN = re.compile(r"python3?\s+(?:-u\s+)?(/tmp/\S+\.py)\b")
STOP = {"grep", "find", "name", "include", "head", "workspace", "self", "true", "false", "none", "return", "import",
        "print", "python", "class", "def", "exclude", "type"}


def _norm(path: str) -> str:
    return re.sub(r"^(\./)+", "", str(path).replace("/workspace/", "").strip("'\""))


_OPERATORS = {"|", "||", "&&", ";", "&", ";;"}


_ESCAPED = {"\\;": "\x00SEMI\x00", "\\|": "\x00PIPE\x00", "\\&": "\x00AMP\x00"}


def _raw_tokens(cmd: str) -> list:
    """POSIX shell word splitting with operators as separate tokens, as RAW tokens. shlex's punctuation mode emits a
    bare `;` for an escaped `\\;` (find -exec ... \\;), which a real shell treats as a literal word, so escaped
    operator characters are hidden behind placeholders. Operator decisions are made on these raw tokens (a
    placeholder is never an operator); _restore() turns a raw token back into the shell word."""
    import shlex
    for k, v in _ESCAPED.items():
        cmd = cmd.replace(k, v)
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    return list(lex)


def _restore(t: str) -> str:
    for k, v in _ESCAPED.items():
        t = t.replace(v, k[1])
    return t


def first_command(cmd: str) -> list:
    """Words of the first simple command, split the way a POSIX shell splits it: quotes respected, so a `|` or `;`
    inside a quoted pattern ('a|b') is part of the word, and an escaped `\\;` is a word, not an operator. Stops at
    the first control operator (| || && ; &) and at the first redirection (> >> < >& and the fd number written just
    before it, as in 2>&1)."""
    try:
        raw = _raw_tokens(cmd)
    except ValueError:                                      # unbalanced quotes: fall back to a plain split
        return cmd.split()
    words = []
    for t in raw:
        if t in _OPERATORS:
            break
        if t and set(t) <= set("<>&"):                      # a redirection operator
            if words and words[-1].isdigit():               # the fd in 2>&1
                words.pop()
            break
        words.append(_restore(t))
    return words


def is_compound(cmd: str) -> bool:
    """True if the command chains several commands at top level (&& || ; &). Pipes are not compound: `| head`,
    `| grep` only filter the output of one action. Quote-aware, like first_command()."""
    try:
        toks = _raw_tokens(cmd)                             # raw: an escaped \; is a placeholder, never an operator
    except ValueError:
        return False
    for i, t in enumerate(toks):
        if t == "||" and i + 1 < len(toks) and toks[i + 1] in ("echo", "true", ":") \
                and not any(x in _OPERATORS for x in toks[i + 1:]):
            continue                    # `grep X . || echo "no match"`: a message when nothing matched, one action
        if t in ("&&", "||", ";", ";;"):
            return True
        if t == "&" and not (i > 0 and set(toks[i - 1]) <= set("<>")):   # background &, not part of 2>&1
            return True
    return False


def kind(call: dict):
    """call: {"name": ..., "arguments": dict or JSON str} -> (kind, detail)"""
    name = call.get("name")
    a = call.get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            a = {}
    a = a or {}
    if name == "submit_patch":
        return "submit", None
    if name == "run_skill_script":
        args = a.get("args") if isinstance(a.get("args"), dict) else {}
        if "edit" in str(a.get("skill_name", "")) and "text" in args:
            try:
                s, e = int(args.get("start")), int(args.get("end"))
            except Exception:
                s = e = None
            return "edit", (_norm(args.get("file", "")), s, e, str(args.get("text", "")))
        if "edit" in str(a.get("skill_name", "")):
            try:
                return "read", (_norm(args.get("file", "")), int(args.get("start")), int(args.get("end")))
            except Exception:
                return "read", (_norm(args.get("file", "")), None, None)
        return "other", a.get("skill_name")
    if name != "run_command":
        return "other", name
    c = str(a.get("command", ""))
    m = SCRIPT_WRITE.search(c)
    if m:
        return "script_write", (m.group(1), m.group(3))
    if is_compound(c):
        # `a && b`, `a; b`: two actions. A thought for it describes both, so it never matches a single teacher step.
        return "other", c
    words = first_command(c)
    m = SCRIPT_RUN.search(" ".join(words))
    if m:
        script = next((w for w in words if w == m.group(1)), None)
        args = tuple(words[words.index(script) + 1:]) if script else ()
        return "script_run", (m.group(1), args)
    if "py_compile" in words:
        return "compile", frozenset(_norm(w) for w in words[words.index("py_compile") + 1:] if w.endswith(".py"))
    if words[:2] == ["git", "diff"] and not re.search(r"--stat|--name-only|--name-status|--cached|--staged", c):
        targets = frozenset(_norm(x) for x in words[2:] if x not in ("--", "HEAD") and not x.startswith("-"))
        return "diff", targets
    m = READ_NL.search(c)
    if m:
        return "read", (_norm(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = READ_SED.search(c)
    if m:
        return "read", (_norm(m.group(3)), int(m.group(1)), int(m.group(2)))
    m = READ_CAT.search(c)
    if m and "<<" not in c:
        return "read", (_norm(m.group(1)), None, None)
    if SEARCH.search(c):
        return "search", c
    return "other", c


def tokens(cmd: str):
    return {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", cmd)} - STOP


def main_pattern(cmd: str):
    """The teacher search's most specific identifier: the longest 4+-char token inside quotes, else in the command;
    for short patterns ("P0", "uid") the first quoted string that is not a file glob; for plain listings
    (`ls -la`, `find . -name "*.py"`) the whole command. Lowercase, whitespace collapsed."""
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", cmd)
    toks = sorted(tokens(" ".join(quoted)) or tokens(cmd), key=len, reverse=True)
    if toks:
        return toks[0]
    pats = [q for q in quoted if not q.startswith("*.")]
    return " ".join((pats[0] if pats else cmd).lower().split()) or None


def _overlap(a, b) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


# Options that consume the next word as their value (so that word is neither the pattern nor a path).
_VALUE_OPTS = {"-e", "-f", "-A", "-B", "-C", "-m", "-d", "-D", "-g", "-t", "-T", "--include", "--exclude",
               "--exclude-dir", "--glob", "--type", "--max-count", "--max-depth", "--context", "--after-context",
               "--before-context", "--regexp", "--file"}


def _path_scope(operands) -> frozenset:
    scope = set()
    for t in operands:
        if any(ch in t for ch in "*?[") and "/" not in t:
            continue                                   # a file-type glob ('*.py') filters files; it is not a scope
        p = _norm(t).rstrip("/")
        if p not in ("", ".", "workspace", "/workspace"):
            scope.add(p)
    return frozenset(scope)


def search_scope(cmd: str) -> frozenset:
    """The directories/files a search command searches, parsed the way the tool parses its arguments (first segment
    of a pipeline). grep / rg / git grep: the first operand is the pattern unless -e/-f gave it, the rest are paths
    (after `--` everything is a path). find: operands before the first expression (-name, (, !) are paths. ls: all
    operands. The whole repository (`.`, `./`, `/workspace`, no path) is the empty set."""
    toks = first_command(cmd)
    if not toks:
        return frozenset()
    if toks[0] == "git" and len(toks) > 1 and toks[1] == "grep":
        tool, rest = "grep", toks[2:]
    else:
        tool, rest = toks[0], toks[1:]
    if tool == "find":
        ops = []
        for t in rest:
            if t.startswith("-") or t in ("(", "!", "\\("):
                break
            ops.append(t)
        return _path_scope(ops)
    if tool == "ls":
        return _path_scope([t for t in rest if not t.startswith("-")])
    if tool in ("grep", "egrep", "fgrep", "rg"):
        pre, post, pattern_given, seen_dd, i = [], [], False, False, 0
        while i < len(rest):
            t = rest[i]
            if seen_dd:
                post.append(t)                          # after `--` every word is a path
            elif t == "--":
                seen_dd = True
            elif t.startswith("--") and "=" in t:       # --include=*.py, --regexp=X
                pattern_given |= t.startswith(("--regexp=", "--file="))
            elif t in _VALUE_OPTS:                      # -e X, -A 3, --include X: skip the value
                pattern_given |= t in ("-e", "-f", "--regexp", "--file")
                i += 1
            elif t.startswith("-") and len(t) > 1:
                if not t.startswith("--") and t[-1] in "ef":   # bundled short flags ending in -e / -f take a value
                    pattern_given = True
                    i += 1
            else:
                pre.append(t)
            i += 1
        # without -e/-f the first operand before `--` is the pattern; all other operands are paths
        return _path_scope((pre if pattern_given else pre[1:]) + post)
    return frozenset()


def consistent(teacher: dict, model: dict, fix_files=(), region_only: bool = False) -> bool:
    """region_only: an edit matches when it changes the same file at an overlapping region (+-5 lines), whatever its
    text. Stage B uses it for edits (diag5): a thought that commits to editing that region is coherent with the
    teacher's edit there, and the teacher's text is exactly what training should teach. Other kinds are unchanged."""
    kt, dt = kind(teacher)
    km, dm = kind(model)
    if kt != km or kt == "other":
        return False
    if kt == "submit":
        return True
    if kt == "diff":
        return dt == dm
    if kt == "search":
        p = main_pattern(dt)
        return bool(p) and p in " ".join(dm.lower().split()) and search_scope(dt) == search_scope(dm)
    if kt == "read":
        (ft, at, bt), (fm, am, bm) = dt, dm
        if ft != fm:
            return False
        if (at is None) != (am is None):        # whole-file read vs range read: different calls
            return False
        if at is None:                          # both read the whole file
            return True
        return _overlap((at, bt), (am, bm)) >= 0.5 * (bt - at + 1)
    if kt == "edit":
        (ft, st, et, tt), (fm, sm, em, tm) = dt, dm
        if ft != fm or st is None or sm is None:
            return False
        if sm > max(et, st) + 5 or max(em, sm) < st - 5:
            return False
        if region_only:
            return True
        return difflib.SequenceMatcher(None, tt, tm, autojunk=False).ratio() >= 0.6
    if kt == "script_write":
        (pt, ct), (pm, cm) = dt, dm
        return pt == pm and difflib.SequenceMatcher(None, ct, cm, autojunk=False).ratio() >= 0.6
    if kt == "script_run":
        return dt == dm
    if kt == "compile":
        return dt == dm and bool(dt)
    return False
