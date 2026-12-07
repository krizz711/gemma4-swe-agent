"""Convert resolved teacher runs (Qwen3-Coder-480B + OpenHands, nebius/SWE-rebench-openhands-trajectories) into
conversations of OUR agent (v8 bundle: run_command + edit-lines), compressed to our budget and verified by replay.

What is kept from a teacher run (only steps it really took, in its order):
  SEARCH  bash searches before its first fix edit whose output names a fix file (at most 3)
  READ    its views of fix files, re-issued as `nl -ba FILE | sed -n 'A,Bp'` (at most 120 lines, at most 4 reads)
  EDIT    every str_replace / insert on a fix file, re-issued as an edit-lines call
then: `python -m py_compile` of the fix files, `git diff`, submit_patch, and a final turn.
Dropped: reproduction scripts, test runs, directory listings, think/task_tracker, anything on non-fix files.

Every tool output is produced, not imagined:
  - reads: nl -ba rendering of the replayed file state (format validated against recorded scorer reads)
  - edits: OUR edit_lines.py run on the replayed file (its exact stdout), and each edit must equal the teacher's
  - searches: the teacher's own output on the same base commit, OpenHands footers removed, paths made relative,
    lines naming files that do not exist in the base tree (the teacher's scratch files) removed
  - compile / diff: run for real on the final files
A run is rejected if any step fails to replay, or the final fix files differ from the teacher's model_patch.

Reasoning (the thought before each call) is left EMPTY here on purpose: the teacher's narration refers to steps we
drop, and Qwen's style would pull Gemma's weights away from its own. A later pass has Gemma write the reasoning for
each given action in its own voice.

Usage: python tools/teacher/convert.py --limit 30 --out research/teacher/converted_sample.jsonl
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "harness" / "src"))
from census import BASH_WRITES, excluded, is_test  # noqa: E402
from census_edits import fix_files  # noqa: E402
from scorer_format import nl_ba, run_error, run_ok, skill_result, submit_result, workspace_tree  # noqa: E402

DATA = Path("C:/dev/gemma4-data/teacher")
CACHE = DATA / "cache"
BUNDLE = ROOT / "submissions" / "v8-vague"          # set by --bundle: whose prompt and edit-lines the data shows
EDIT_LINES = BUNDLE / "skills" / "edit-lines" / "scripts" / "edit_lines.py"
SYSTEM_SOURCE = ROOT / "research" / "v9_vs_v8" / "calls.jsonl.gz"     # a recorded v8 request: exact system message
GH = shutil.which("gh") or r"C:\Program Files\GitHub CLI\gh.exe"
GIT = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
WORKROOT = DATA / "w"
FRESH_READS = True          # --no-fresh-reads turns off the read inserted before an edit whose lines were not just shown
FRESH_CONTEXT = 3           # the lines that must be visible around an edit region (as covers() requires)
FRESH_WINDOW = 10           # the inserted read shows this many lines on each side of the region
SHOWN_LINE = re.compile(r"^\s*(\d+)\| ", re.M)      # edit_lines.numbered() output
WORKROOT.mkdir(parents=True, exist_ok=True)
MAX_READ = 120
SEARCH_RE = re.compile(r"^\s*(git grep|grep|rg|find|ls)\b|\|\s*(grep|xargs grep)\b")
FOOTER_RE = re.compile(r"\n?\[(The command completed with exit code \d+\.|Current working directory: [^\]]*|"
                       r"Python interpreter: [^\]]*|Command finished with exit code \d+)\]")


class Reject(Exception):
    pass


# ---------------------------------------------------------------------------- sources
def v8_system_message() -> str:
    import gzip
    for l in gzip.open(SYSTEM_SOURCE, "rt", encoding="utf-8"):
        r = json.loads(l)
        if r["arm"] == "v8":
            return r["messages"][0]["content"]
    raise RuntimeError("no v8 request found")


def system_message(bundle: Path) -> str:
    """The system message the harness builds for `bundle`: its prompts/system.md followed by the fixed ADK suffix.
    The suffix is taken from a recorded v8 request, after checking that request is exactly v8's system.md + suffix."""
    rec = v8_system_message()
    v8_md = (ROOT / "submissions" / "v8-vague" / "prompts" / "system.md").read_text(encoding="utf-8")
    if not rec.startswith(v8_md):
        raise RuntimeError("recorded v8 system message is not v8 system.md + suffix; cannot rebuild other bundles")
    md = (bundle / "prompts" / "system.md").read_text(encoding="utf-8")
    return md + rec[len(v8_md):]


def v8_tools() -> list:
    import gzip
    for l in gzip.open(SYSTEM_SOURCE, "rt", encoding="utf-8"):
        r = json.loads(l)
        if r["arm"] == "v8" and r.get("tools"):
            return r["tools"]
    raise RuntimeError("no v8 tools found")


def task_prompt(repo: str, problem: str, tree: str) -> str:
    from swegemma.harness.agent_runner import build_agent_prompt
    task = SimpleNamespace(repo=repo, problem_statement=problem, hints_text="", base_commit=None)
    cfg = SimpleNamespace(budget=SimpleNamespace(time_minutes=8.0, tool_calls=28, turns=80, cost_usd=None),
                          harness=SimpleNamespace(command_timeout_seconds=240, max_stdout_chars=5000,
                                                  max_file_lines=None, max_file_chars=None),
                          enable_sandbox_testing=True, graph_dir=None, embeddings_dir=None)
    return build_agent_prompt(task, cfg, tree)


def atomic_write(p: Path, data: bytes):
    """Parallel workers may fetch the same file: write a private temp file, then rename over the target."""
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)


def fetch_file(repo: str, sha: str, path: str) -> str:
    import hashlib
    p = CACHE / "files" / (hashlib.sha1(f"{repo}@{sha}:{path}".encode()).hexdigest() + ".txt")   # flat: Windows MAX_PATH
    if not p.exists():
        url = f"https://raw.githubusercontent.com/{repo}/{sha}/{path}"
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:
            raise Reject(f"fetch:{type(e).__name__}")
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(p, data)
    raw = p.read_bytes()
    if b"\r\n" in raw:
        raise Reject("crlf_file")          # line arithmetic and our LF rendering would disagree
    return raw.decode("utf-8")


def fetch_tree(repo: str, sha: str):
    p = CACHE / "trees" / f"{repo.replace('/', '__')}__{sha}.json"
    if not p.exists():
        r = subprocess.run([GH, "api", f"repos/{repo}/git/trees/{sha}?recursive=1"], capture_output=True, text=True,
                           encoding="utf-8")
        if r.returncode != 0:
            raise Reject("tree_api")
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(p, r.stdout.encode("utf-8"))
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("truncated"):
        raise Reject("tree_truncated")
    files = [t["path"] for t in d["tree"] if t["type"] == "blob"]
    dirs = {t["path"] for t in d["tree"] if t["type"] == "tree"}
    return files, dirs


# ---------------------------------------------------------------------------- teacher steps
def teacher_steps(traj):
    """-> [(content_of_message, tool_name, args, observation)] in order."""
    obs = {m.get("tool_call_id"): (m.get("content") or "") for m in traj if m.get("role") == "tool"}
    steps = []
    for m in traj:
        for tc in (m.get("tool_calls") or []):
            try:
                a = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
                a = None
            steps.append((m.get("content") or "", tc["function"]["name"], a, obs.get(tc["id"], "")))
    return steps


def repo_dir_of(traj) -> str:
    m = re.search(r"<uploaded_files>\s*(/workspace/[^\s<]+)", traj[1].get("content") or "")
    if not m:
        raise Reject("no_upload_dir")
    return m.group(1).rstrip("/")


def relpath(p: str, wdir: str) -> str:
    p = str(p or "")
    if p.startswith(wdir + "/"):
        p = p[len(wdir) + 1:]
    return re.sub(r"^(\./)+", "", p)


def strip_echo(cmd: str, out: str) -> str:
    """OpenHands sometimes echoes the command (multi-line ones too) before its output (~7% of bash results)."""
    c = cmd.strip()
    if c and out.startswith(c):
        return out[len(c):].lstrip("\n")
    return out


def clean_search(cmd: str, out: str, wdir: str, tree_files: set):
    """Teacher bash search -> (our command, our stdout) or None."""
    out = strip_echo(cmd, out)
    c = re.sub(r"^\s*cd\s+" + re.escape(wdir) + r"/?\s*&&\s*", "", cmd)
    if wdir in c:
        c = c.replace(wdir + "/", "").replace(wdir, ".")
    if "cd " in c or not SEARCH_RE.search(c) or BASH_WRITES.search(c):
        return None
    o = FOOTER_RE.sub("", out).replace(wdir + "/", "").replace(wdir, ".")
    keep = []
    for line in o.split("\n"):
        m = re.match(r"^(?:\./)?([\w./-]+\.\w+)(?=[:\s]|$)", line)
        if m and m.group(1) not in tree_files:
            continue                        # a scratch file the teacher created; it does not exist for us
        keep.append(line)
    o = "\n".join(keep).rstrip("\n")
    return c.strip(), (o + "\n") if o else ""


# ---------------------------------------------------------------------------- edit replay with OUR edit-lines
def str_replace_to_lines(content: str, old: str, new: str):
    """Teacher str_replace -> (start, end, text) for edit-lines, or Reject."""
    if not old or content.count(old) != 1:
        raise Reject("str_replace_not_unique")
    idx, end_idx = content.find(old), content.find(old) + len(old)
    S = content.rfind("\n", 0, idx) + 1
    E = content.find("\n", end_idx - 1)
    if E == -1:
        E = len(content)
    if old.endswith("\n"):
        if not new.endswith("\n"):
            raise Reject("str_replace_joins_lines")
        new = new[:-1]
        E = end_idx - 1
    start = content.count("\n", 0, idx) + 1
    end = content.count("\n", 0, E) + 1
    text = content[S:idx] + new + content[end_idx:E] if not old.endswith("\n") else content[S:idx] + new
    return start, end, text


def run_edit_lines(work: Path, rel: str, start: int, end: int, text: str):
    """-> (stdout, stderr) of OUR edit_lines.py. Its compile check makes Python 3.12+ (the scorer runs 3.12) print
    SyntaxWarnings about the repo's own old escapes; the harness returns those as stderr with status "warning", so they
    are kept. Only a real crash rejects the run."""
    # UTF-8 output as on the scorer (Linux): on Windows the child otherwise prints in cp1252 and crashes, or emits
    # bytes the parent cannot decode, on a non-ASCII edit (12 runs lost that way on 17 Oct).
    env = dict(os.environ, PWD=str(work), PYTHONPATH=str(work), PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    r = subprocess.run([sys.executable, str(EDIT_LINES), "--file", rel, "--start", str(start), "--end", str(end),
                        "--text", text], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0 or "Traceback" in r.stderr:
        if os.environ.get("TCONV_DEBUG"):
            print("EDIT_LINES STDERR:", r.stderr[-600:], "| text starts:", repr(text[:60]), file=sys.stderr)
        raise Reject("edit_lines_crash")
    return r.stdout, r.stderr


def git(work: Path, *args) -> str:
    return subprocess.run([GIT, "-c", "core.autocrlf=false", *args], cwd=work, capture_output=True, text=True, encoding="utf-8",
                          env=dict(os.environ, GIT_AUTHOR_NAME="x", GIT_AUTHOR_EMAIL="x@x", GIT_COMMITTER_NAME="x",
                                   GIT_COMMITTER_EMAIL="x@x")).stdout


# ---------------------------------------------------------------------------- one run
def call(name, args, cid):
    return {"type": "function", "id": cid, "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def net_hunks(base: str, final: str, gap: int = 3):
    """Base -> final as edit-lines operations on BASE line numbers: [(start, end, new_lines)], 1-indexed inclusive,
    end = start - 1 meaning "insert before start". Changes within `gap` unchanged lines are merged into one region,
    the way a person edits one block. The teacher's own sequence of edits is not replayed: when it rewrote its own
    code after a test run we drop, the student would see churn with no visible reason."""
    # compare REAL lines: a final newline is a line terminator, not an extra empty line (else an append at EOF gets
    # line number n+2, which edit-lines rightly refuses)
    if base.endswith("\n") != final.endswith("\n"):
        raise Reject("eof_newline_changes")
    if base.endswith("\n"):
        base, final = base[:-1], final[:-1]
    a, b = base.split("\n"), final.split("\n")
    hunks = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if hunks and i1 - hunks[-1][1] <= gap:
            hunks[-1][1], hunks[-1][3] = i2, j2
        else:
            hunks.append([i1, i2, j1, j2])
    return [(i1 + 1, i2, b[j1:j2]) for i1, i2, j1, j2 in hunks]


EXIT_RE = re.compile(r"\[(?:The command completed with exit code|Command finished with exit code) (\d+)\.?\]")
PY_RUN_RE = re.compile(r"\bpython3?\s+(?:-u\s+)?(\S+\.py)\b")


def scratch_runs(steps, wdir, ff, tree_set):
    """Reproduction scripts the teacher wrote (editor create outside the repo's files) and every run of them:
    -> [(step_index, name, content_at_run, cleaned_output, exit_code)]"""
    content, runs = {}, []
    for k, (_, name, a, obs) in enumerate(steps):
        if not a:
            continue
        if name == "str_replace_editor":
            p = relpath(a.get("path", ""), wdir)
            if p in ff or p in tree_set or not p.endswith(".py"):
                continue
            if a.get("command") == "create":
                content[p] = a.get("file_text") or ""
            elif a.get("command") == "str_replace" and p in content and (a.get("old_str") or "") in content[p]:
                content[p] = content[p].replace(a["old_str"], a.get("new_str") or "", 1)
        elif name == "execute_bash":
            m = PY_RUN_RE.search(str(a.get("command", "")))
            if not m:
                continue
            p = relpath(m.group(1), wdir)
            if p not in content:
                continue
            code = EXIT_RE.findall(obs)
            out = FOOTER_RE.sub("", strip_echo(str(a.get("command", "")), obs))
            out = out.replace(f"{wdir}/{p}", f"/tmp/{Path(p).name}").replace(wdir + "/", "/workspace/").replace(wdir, "/workspace")
            runs.append((k, p, content[p], out.strip("\n"), int(code[-1]) if code else 0))
    return runs


def convert(row, task, system_msg, stats) -> dict:
    traj = row["trajectory"]
    wdir = repo_dir_of(traj)
    ff = fix_files(row["model_patch"])
    if not ff or len(ff) > 3:
        raise Reject("fix_files_0_or_gt3")
    if sum(v[0] + v[1] for v in ff.values()) > 100:
        raise Reject("fix_gt_100_lines")
    repo, sha = task["repo"], task["base_commit"]
    tree_files, tree_dirs = fetch_tree(repo, sha)
    tree_set = set(tree_files)
    base = {f: fetch_file(repo, sha, f) for f in ff}
    steps = teacher_steps(traj)
    fix_edit_idx = []
    for k, (_, name, a, _) in enumerate(steps):
        if not a:
            continue
        if name == "execute_bash":
            cmd = str(a.get("command", ""))
            if BASH_WRITES.search(cmd) and any(f.split("/")[-1] in cmd for f in ff):
                raise Reject("fix_file_changed_by_bash")
        if name == "str_replace_editor" and relpath(a.get("path", ""), wdir) in ff:
            if a.get("command") in ("undo_edit", "create"):
                raise Reject(f"editor_{a.get('command')}_on_fix_file")
            if a.get("command") in ("str_replace", "insert"):
                fix_edit_idx.append(k)
    if not fix_edit_idx:
        raise Reject("no_fix_edit")
    first_fix, last_fix = fix_edit_idx[0], fix_edit_idx[-1]

    work = Path(tempfile.mkdtemp(prefix="w", dir=WORKROOT))   # short root: Windows MAX_PATH
    try:
        git(work, "init", "-q")
        for f, c in base.items():
            (work / f).parent.mkdir(parents=True, exist_ok=True)
            (work / f).write_text(c, encoding="utf-8", newline="")
        git(work, "add", "-A")
        git(work, "commit", "-qm", "base")
        # stored patches lack the final newline, which git reads as a corrupt last line
        (work / "teacher.patch").write_text(row["model_patch"].rstrip("\n") + "\n", encoding="utf-8", newline="")
        inc = []
        for f in ff:
            inc += ["--include", f]
        ap = subprocess.run([GIT, "-c", "core.autocrlf=false", "apply", *inc, "teacher.patch"], cwd=work,
                            capture_output=True, text=True)
        if ap.returncode != 0:
            raise Reject("teacher_patch_does_not_apply")
        if any(not (work / f).exists() for f in ff):
            raise Reject("patch_deletes_file")              # edit-lines cannot delete a file
        expected = {f: (work / f).read_text(encoding="utf-8") for f in ff}
        git(work, "checkout", "-q", "--", ".")
        (work / "teacher.patch").unlink()

        hunks = {f: net_hunks(base[f], expected[f]) for f in ff}
        if sum(len(h) for h in hunks.values()) > 6:
            raise Reject("more_than_6_regions")
        if any(e - s + 1 > 90 for h in hunks.values() for s, e, _ in h):
            raise Reject("region_longer_than_a_read")

        msgs = [{"role": "system", "content": system_msg},
                {"role": "user", "content": task_prompt(repo, task["problem_statement"],
                                                        workspace_tree(tree_files, tree_dirs))}]
        cid = 0
        counts = collections.Counter()

        def add(name, args, result):
            nonlocal cid
            cid += 1
            i = f"call_{cid}"
            msgs.append({"role": "assistant", "content": None, "reasoning_content": "", "tool_calls": [call(name, args, i)]})
            msgs.append({"role": "tool", "tool_call_id": i, "content": result})

        # 1. searches the teacher ran before its first fix edit that name a fix file (at most 3)
        for k, (_, name, a, obs) in enumerate(steps[:first_fix]):
            if name != "execute_bash" or not a or counts["search"] >= 3:
                continue
            cs = clean_search(str(a.get("command", "")), obs, wdir, tree_set)
            if cs and cs[1] and any(f in cs[1] for f in ff):
                add("run_command", {"command": cs[0]}, run_ok(cs[1]))
                counts["search"] += 1

        # 2. reads that cover every region to be edited: the teacher's own views first, then a read for any region
        #    it never viewed by line (it found the text some other way; our edit-lines needs the numbers)
        windows = []
        for k, (_, name, a, _) in enumerate(steps[:first_fix]):
            if name != "str_replace_editor" or not a or a.get("command") != "view":
                continue
            f = relpath(a.get("path", ""), wdir)
            if f not in ff:
                continue
            n = len(base[f].split("\n"))
            vr = a.get("view_range")
            if isinstance(vr, list) and len(vr) == 2:
                lo, hi = int(vr[0]), (n if int(vr[1]) == -1 else int(vr[1]))
            elif n <= MAX_READ:
                lo, hi = 1, n
            else:
                lo, hi = max(1, hunks[f][0][0] - 30), max(1, hunks[f][0][0] - 30) + MAX_READ - 1
            hi = min(hi, lo + MAX_READ - 1, n)
            windows.append((f, lo, hi, "teacher"))
        nlines = {f: len(base[f].split("\n")) for f in ff}

        def covers(w, f, s, e):
            # a read covers a region when it shows 3 lines of context on each side (clamped to the file's ends)
            return w[0] == f and w[1] <= max(1, s - 3) and w[2] >= min(nlines[f], max(e, s) + 3)

        # For each region, the FIRST of the teacher's own views that covers it; otherwise one added read.
        chosen = []
        for f in ff:
            for s, e, _ in hunks[f]:
                w = next((w for w in windows if covers(w, f, s, e)), None)
                if w is None:
                    lo = max(1, s - 20)
                    w = (f, lo, min(nlines[f], max(max(e, s) + 20, lo + 39), lo + MAX_READ - 1), "added")
                    if not covers(w, f, s, e):
                        raise Reject("edit_region_not_read")
                if w not in chosen:
                    chosen.append(w)
        # keep the teacher's order for its own views; added reads come after them
        chosen.sort(key=lambda w: (w[3] == "added", windows.index(w) if w in windows else 0))
        if len(chosen) > 5:
            raise Reject("more_than_5_reads_needed")
        for f, lo, hi, src in chosen:
            add("run_command", {"command": f"nl -ba {f} | sed -n '{lo},{hi}p'"},
                run_ok(nl_ba(base[f].split("\n"), lo, hi)))
            counts["read"] += 1
            counts["read_added"] += src == "added"

        # 3. the teacher's reproduction: its script and its REAL output on the unfixed code (at most one run)
        runs = scratch_runs(steps, wdir, ff, tree_set)
        pre = [r for r in runs if r[0] < first_fix and r[3]]
        post = [r for r in runs if r[0] > last_fix and r[3]]
        repro = pre[-1] if pre else None
        if repro and (len(repro[2].split("\n")) > 80 or "\nEOF\n" in "\n" + repro[2] + "\n" or len(repro[3]) > 3000):
            repro = None
        if repro:
            name = Path(repro[1]).name
            add("run_command", {"command": f"cat > /tmp/{name} << 'EOF'\n{repro[2].rstrip(chr(10))}\nEOF"}, run_ok(""))
            add("run_command", {"command": f"timeout 60 python /tmp/{name}"},
                run_ok(repro[3] + "\n") if repro[4] == 0 else run_error(repro[3] + "\n", "", repro[4]))
            counts["repro"] += 1

        # 4. the net fix, bottom-up per file so every line number is the one just read.
        #    Fresh reads (17 Oct, diag3/4): Gemma edits by line number only right after an output that shows those
        #    lines (at teacher edit steps it re-read the region first 114/258 times, even after a thought planning the
        #    edit), while only 24% of teacher edits followed such an output. So an edit whose lines the immediately
        #    preceding output did not show (with FRESH_CONTEXT lines around them) gets a read of the current file
        #    state first. `shown` is that window: the last read, or the region edit-lines printed after an edit.
        shown = chosen[-1][:3] if chosen and not repro else None
        for f in ff:
            for s, e, new in sorted(hunks[f], reverse=True):
                # edit-lines drops ONE trailing newline from text; a block ending in a blank line needs one more
                text = "\n".join(new) + ("\n" if new and new[-1] == "" else "")
                if not new and e < s:
                    raise Reject("empty_insert")
                if new == [""]:
                    raise Reject("blank_line_replacement")   # edit-lines reads an empty text as delete
                if FRESH_READS:
                    cur = (work / f).read_text(encoding="utf-8").split("\n")
                    need_lo, need_hi = max(1, s - FRESH_CONTEXT), min(len(cur), max(e, s) + FRESH_CONTEXT)
                    if not (shown and shown[0] == f and shown[1] <= need_lo and shown[2] >= need_hi):
                        lo, hi = max(1, s - FRESH_WINDOW), min(len(cur), max(e, s) + FRESH_WINDOW)
                        add("run_command", {"command": f"nl -ba {f} | sed -n '{lo},{hi}p'"}, run_ok(nl_ba(cur, lo, hi)))
                        counts["read_fresh"] += 1
                out, err = run_edit_lines(work, f, s, e, text)
                if out.startswith("NOT APPLIED"):
                    raise Reject("edit_refused_compile")
                add("run_skill_script", {"skill_name": "edit-lines", "file_path": "scripts/edit_lines.py",
                                         "args": {"file": f, "start": s, "end": e, "text": text}},
                    skill_result("edit-lines", "scripts/edit_lines.py", out, err))
                counts["edit"] += 1
                nums = [int(m.group(1)) for m in SHOWN_LINE.finditer(out.split("\nNow:\n", 1)[-1])] if "\nNow:\n" in out else []
                shown = (f, min(nums), max(nums)) if nums else None
        state = {f: (work / f).read_text(encoding="utf-8") for f in ff}
        if any(state[f] != expected[f] for f in ff):
            if os.environ.get("TCONV_DEBUG"):
                for f in ff:
                    if state[f] != expected[f]:
                        d = list(difflib.unified_diff(expected[f].split("\n"), state[f].split("\n"), "expected", "replayed",
                                                      lineterm="", n=1))
                        print(f"FINAL DIFF {row['instance_id']} {f} hunks={[(s, e, len(n)) for s, e, n in hunks[f]]}\n"
                              + "\n".join(d[:14]), file=sys.stderr)
            raise Reject("final_state_differs_from_teacher_patch")

        # 5. the teacher's re-run of the same script on the fixed code (its real output)
        if repro:
            again = [r for r in post if r[1] == repro[1] and r[2] == repro[2]]
            if again and len(again[0][3]) <= 3000:
                r = again[0]
                add("run_command", {"command": f"timeout 60 python /tmp/{Path(r[1]).name}"},
                    run_ok(r[3] + "\n") if r[4] == 0 else run_error(r[3] + "\n", "", r[4]))
                counts["rerun"] += 1

        # 6. compile check, diff review, submit
        py = [f for f in ff if f.endswith(".py")]
        for f in py:
            try:
                compile(state[f], f, "exec")
            except SyntaxError:
                raise Reject("final_does_not_compile")
        if py:
            add("run_command", {"command": "python -m py_compile " + " ".join(py)}, run_ok(""))
        add("run_command", {"command": "git diff"}, run_ok(git(work, "diff")))
        git(work, "add", "-N", ".")
        add("submit_patch", {}, submit_result(git(work, "diff", "--binary")))
        msgs.append({"role": "assistant", "content": None, "reasoning_content": "Done."})
        stats["kept_calls"].append(cid)
        return {"trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"], "repo": repo,
                "fix_files": list(ff), "fix_lines": sum(v[0] + v[1] for v in ff.values()), "n_calls": cid,
                "counts": dict(counts), "teacher_calls": len(steps), "difficulty": task.get("difficulty"),
                "messages": msgs}
    finally:
        rmtree_force(work)


def rmtree_force(path: Path):
    """git marks object files read-only, and on Windows rmtree then fails silently; clear the flag and retry."""
    import stat

    def onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)


def load_tasks():
    t = pa.concat_tables([pq.read_table(DATA / f"rebench_test_{i}.parquet",
                                        columns=["instance_id", "repo", "base_commit", "problem_statement", "meta"])
                          for i in ("0000", "0001")])
    out = {}
    for r in t.to_pylist():
        llm = (r.get("meta") or {}).get("llm_score") or {}
        out[r["instance_id"]] = dict(repo=r["repo"], base_commit=r["base_commit"],
                                     problem_statement=r["problem_statement"], difficulty=llm.get("difficulty_score"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30, help="number of runs to ATTEMPT")
    ap.add_argument("--per-instance", type=int, default=1)
    ap.add_argument("--per-repo", type=int, default=4)
    ap.add_argument("--out", default="research/teacher/converted_sample.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bundle", default="submissions/v8-vague", help="bundle whose prompt + edit-lines the data shows")
    ap.add_argument("--target", type=int, default=0,
                    help="selection mode: keep converting until this many runs are KEPT, chosen by plan_selection()")
    ap.add_argument("--no-fresh-reads", action="store_true",
                    help="do not insert a read before an edit whose lines the preceding output did not show")
    a = ap.parse_args()
    global BUNDLE, EDIT_LINES, FRESH_READS
    FRESH_READS = not a.no_fresh_reads
    BUNDLE = (ROOT / a.bundle).resolve()
    EDIT_LINES = BUNDLE / "skills" / "edit-lines" / "scripts" / "edit_lines.py"
    assert EDIT_LINES.exists(), EDIT_LINES
    print(f"bundle {BUNDLE.name}: edit-lines {EDIT_LINES.relative_to(ROOT)}")
    if a.target:
        return main_select(a)
    tasks = load_tasks()
    system_msg = system_message(BUNDLE)
    stats = collections.Counter()
    stats_lists = {"kept_calls": []}
    per_inst, per_repo = collections.Counter(), collections.Counter()
    pf = pq.ParquetFile(DATA / "swe_rebench_oh.parquet")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    attempted = 0
    with out.open("w", encoding="utf-8") as fh:
        for batch in pf.iter_batches(batch_size=128, columns=["trajectory_id", "instance_id", "repo", "trajectory",
                                                             "model_patch", "resolved"]):
            for row in batch.to_pylist():
                if attempted >= a.limit:
                    break
                if not row["resolved"] or excluded(row["repo"]) or row["instance_id"] not in tasks:
                    continue
                if per_inst[row["instance_id"]] >= a.per_instance or per_repo[row["repo"]] >= a.per_repo:
                    continue
                attempted += 1
                try:
                    ex = convert(row, tasks[row["instance_id"]], system_msg, stats_lists)
                except Reject as e:
                    stats[f"reject:{e}"] += 1
                    continue
                except Exception as e:      # a converter bug, not a data property: count it separately and look at it
                    stats[f"ERROR:{type(e).__name__}:{str(e)[-90:]}"] += 1
                    continue
                stats["kept"] += 1
                per_inst[row["instance_id"]] += 1
                per_repo[row["repo"]] += 1
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
            if attempted >= a.limit:
                break
    kc = sorted(stats_lists["kept_calls"])
    print(f"attempted {attempted}; " + ", ".join(f"{k} {v}" for k, v in stats.most_common()))
    if kc:
        print(f"kept runs: calls min {kc[0]} median {kc[len(kc) // 2]} max {kc[-1]}")
    print(f"-> {out}")


def plan_selection(tasks, per_repo: int, seed: int = 0):
    """One run per task: the teacher's MOST DIRECT resolved run (fewest calls). Tasks ordered hardest first
    (nebius difficulty score 3, 2, 1, 0, unknown) and, within a difficulty, round-robin over repos so no repo
    dominates; at most per_repo tasks per repo. -> [trajectory_id] in conversion order."""
    import random
    pf = pq.ParquetFile(DATA / "swe_rebench_oh.parquet")
    best = {}                                   # instance -> (n_calls, trajectory_id, repo)
    for batch in pf.iter_batches(batch_size=512, columns=["trajectory_id", "instance_id", "repo", "trajectory", "resolved"]):
        for row in batch.to_pylist():
            if not row["resolved"] or excluded(row["repo"]) or row["instance_id"] not in tasks:
                continue
            n = sum(len(m.get("tool_calls") or []) for m in row["trajectory"] or [])
            cur = best.get(row["instance_id"])
            if cur is None or n < cur[0]:
                best[row["instance_id"]] = (n, row["trajectory_id"], row["repo"])
    rng = random.Random(seed)
    by_diff = collections.defaultdict(lambda: collections.defaultdict(list))
    for inst, (n, tid, repo) in best.items():
        d = tasks[inst].get("difficulty")
        by_diff[d if isinstance(d, int) and d >= 0 else -1][repo].append(tid)
    order, taken = [], collections.Counter()
    for d in sorted(by_diff, reverse=True):
        repos = sorted(by_diff[d])
        rng.shuffle(repos)
        for r in repos:
            rng.shuffle(by_diff[d][r])
        while any(by_diff[d][r] for r in repos):
            for r in repos:
                if by_diff[d][r] and taken[r] < per_repo:
                    order.append(by_diff[d][r].pop())
                    taken[r] += 1
                elif by_diff[d][r]:
                    by_diff[d][r].clear()
    print(f"plan: {len(best)} tasks with a resolved run; {len(order)} in order after the per-repo cap of {per_repo}")
    return order


def main_select(a):
    tasks = load_tasks()
    system_msg = system_message(BUNDLE)
    order = plan_selection(tasks, a.per_repo)
    want = set(order)
    rows = {}
    pf = pq.ParquetFile(DATA / "swe_rebench_oh.parquet")
    for batch in pf.iter_batches(batch_size=256, columns=["trajectory_id", "instance_id", "repo", "trajectory",
                                                         "model_patch", "resolved"]):
        for row in batch.to_pylist():
            if row["trajectory_id"] in want:
                rows[row["trajectory_id"]] = row
    stats, stats_lists, kept = collections.Counter(), {"kept_calls": []}, 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        # Network-bound (GitHub raw + tree API), so convert in parallel; results are written in PLAN order so the
        # kept set is the same as a sequential run (hardest tasks first), whatever finishes first.
        from concurrent.futures import ThreadPoolExecutor

        def one(tid):
            row = rows[tid]
            try:
                return convert(row, tasks[row["instance_id"]], system_msg, stats_lists), None
            except Reject as e:
                return None, f"reject:{e}"
            except Exception as e:
                return None, f"ERROR:{type(e).__name__}:{str(e)[-90:]}"
        i = 0
        with ThreadPoolExecutor(a.workers) as pool:
            for start in range(0, len(order), a.workers * 4):
                if kept >= a.target:
                    break
                for ex, err in pool.map(one, order[start:start + a.workers * 4]):
                    i += 1
                    if kept >= a.target:
                        break
                    if err:
                        stats[err] += 1
                        continue
                    kept += 1
                    fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    if kept % 100 == 0:
                        print(f"  {kept} kept after {i} attempted", flush=True)
    print(f"kept {kept} of {i} attempted; " + ", ".join(f"{k} {v}" for k, v in stats.most_common()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
