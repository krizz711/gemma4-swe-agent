"""Research loop, step 1: one normalized record per archived agent run.

Joins, for every archive under ARCHIVE that has rows.jsonl and calls.jsonl.gz: the run's outcome row, its model calls
(grouped by run_id; archives from before 24 Oct have none and ran each arm on each task once, so (arm, task) is the key),
the task's gold patch (files and base-commit hunk ranges, from any tasks*.jsonl found in the archives), the task's
difficulty (solve rate over all OTHER archives' runs) and behaviour signals parsed from the tool calls:
  edits     every edit attempt: tool, file, base-ish line range (edit-lines numbers; edit_file/write_file/shell edits are
            file-level), status applied / refused / broken (the call arrived without its required arguments)
  reads     file reads with line ranges (nl -ba | sed -n, sed -n, cat, read_file, edit-lines show, the context skill)
  checks    commands that run code after the last applied edit, and whether their output shows a failure
  summaries harness conversation summaries before submit_patch; broken-call streaks; time and call budget endings.
Output: research/loop/runs.jsonl.gz, one JSON object per run.

Usage: python tools/research_loop/normalize.py [--archive C:/dev/g4-rollouts] [--out research/loop/runs.jsonl.gz]
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re

SUMMARY = "The following is a conversation history between a user and an AI"
REFUSED = ("NOT APPLIED", "NOT CREATED", "REFUSED:", "Bad range ", "No such file:", "edit_lines needs args",
           "start and end must be line numbers", "Give either text")
RANGE1 = re.compile(r"(?:nl -ba|cat -n|cat)\s+(\S+?\.\w+)\s*\|\s*sed -n\s*['\"]?(\d+),(\d+)p")
RANGE2 = re.compile(r"sed -n\s*['\"]?(\d+),(\d+)p['\"]?\s+(\S+?\.\w+)")
WHOLE = re.compile(r"(?:^|[;&|]\s*)(?:nl -ba|cat -n|cat|head -n?\s*\d*|tail -n?\s*\d*)\s+(\S+?\.py)\s*(?:$|[;&|])")
CONTEXT_HDR = re.compile(r"^== \S+ in (\S+) lines (\d+)-(\d+)", re.M)
SHELL_EDIT = re.compile(r"sed -i\S*\s+(?:-e\s+)?(?:'[^']*'|\"[^\"]*\")\s+(\S+\.py)|(?<![<>])>\s*(?!/tmp)(\S+\.py)\b")
RUNS_CODE = re.compile(r"\bpytest\b|python3?\s+(-c\b|-\s*<<|<<|-m\s+pytest|/tmp/|\S+\.py)")
FAIL_OUT = re.compile(r"\b(FAILED|ERROR|Traceback|AssertionError|\d+ failed|SyntaxError|ImportError|ModuleNotFoundError)\b")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@(.*)$")
TITLE_NOISE = re.compile(r"https?://\S+|(?:fixes|closes|resolves)\s+#?\d+|#\d+", re.I)


def norm_path(p: str) -> str:
    p = (p or "").strip().strip("'\"`")
    for pre in ("/workspace/", "./", "a/", "b/"):
        if p.startswith(pre):
            p = p[len(pre):]
    return p


def gold_of(patch: str) -> dict:
    """{file: [(start, end, funcname)]} in base-commit lines, from a unified diff."""
    out, cur = collections.defaultdict(list), None
    for line in (patch or "").splitlines():
        if line.startswith("diff --git "):
            cur = norm_path(line.split(" b/", 1)[-1])
        elif line.startswith("+++ ") and not line.startswith("+++ /dev/null"):   # patches without 'diff --git' headers
            cur = norm_path(line[4:].split("\t")[0])
        m = HUNK.match(line)
        if m and cur:
            start, n = int(m.group(1)), int(m.group(2) or 1)
            out[cur].append((start, start + max(n, 1) - 1, m.group(3).strip()[:80]))
    return dict(out)


def vague(statement: str) -> bool:
    """Title-like issue: under 25 words once links and 'Fixes #N' are removed (our 11 Oct definition, simplified)."""
    return len(TITLE_NOISE.sub(" ", statement or "").split()) < 25


def args_of(tc):
    try:
        a = json.loads(tc["function"].get("arguments") or "{}")
    except ValueError:
        a = {}
    return a if isinstance(a, dict) else {}


def as_int(x, default=None):
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return default


def parse_run(calls, obs):
    """Behaviour signals of one run from its time-ordered model calls."""
    edits, reads, checks = [], [], []
    summaries = broken_streak = max_broken_streak = 0
    submitted = False
    step = 0
    for c in calls:
        if c["summary"]:
            if not submitted:
                summaries += 1
            continue
        for tc in c["tcs"]:
            step += 1
            name, a, o = tc["function"]["name"], args_of(tc), obs.get(tc["id"], "")
            broken = False
            if name == "submit_patch":
                submitted = True
            elif name == "run_skill_script":
                inner = a.get("args") if isinstance(a.get("args"), dict) else {}
                broken = "INVALID_ARGUMENTS" in o or "SKILL_NOT_FOUND" in o
                if "text" in inner or "delete" in inner:
                    s = as_int(inner.get("start"))
                    e = as_int(inner.get("end"), s)
                    status = "broken" if broken else ("refused" if any(m in o for m in REFUSED) else
                                                      "applied" if ("Replaced lines" in o or "Created" in o) else "other")
                    edits.append(dict(step=step, tool="edit-lines", file=norm_path(str(inner.get("file", ""))), start=s,
                                      end=e, status=status))
                elif "symbol" in inner and not broken:
                    reads += [dict(step=step, file=norm_path(m.group(1)), start=int(m.group(2)), end=int(m.group(3)))
                              for m in CONTEXT_HDR.finditer(o)]
                elif inner.get("file") and not broken:
                    s = as_int(inner.get("start"), 1)
                    reads.append(dict(step=step, file=norm_path(str(inner["file"])), start=s, end=as_int(inner.get("end"), s)))
            elif name == "edit_file":
                broken = "mandatory input parameters" in o
                status = "broken" if broken else ("applied" if '"status": "ok"' in o else "refused")
                edits.append(dict(step=step, tool="edit_file", file=norm_path(str(a.get("filepath", ""))), start=None,
                                  end=None, status=status))
            elif name == "write_file":
                fp = norm_path(str(a.get("filepath", "")))
                if fp and not fp.startswith("/tmp"):
                    edits.append(dict(step=step, tool="write_file", file=fp, start=None, end=None,
                                      status="applied" if '"status": "ok"' in o or "rror" not in o[:200] else "refused"))
            elif name == "read_file":
                fp = norm_path(str(a.get("filepath", "")))
                s = as_int(a.get("start_line"), 1)
                reads.append(dict(step=step, file=fp, start=s, end=as_int(a.get("end_line"), 10 ** 6)))
            elif name == "run_command":
                cmd = a.get("command", "") or ""
                for m in SHELL_EDIT.finditer(cmd):
                    fp = norm_path(m.group(1) or m.group(2) or "")
                    if fp and not fp.startswith(("/tmp", "tmp/")):
                        edits.append(dict(step=step, tool="shell", file=fp, start=None, end=None, status="applied"))
                if RUNS_CODE.search(cmd):
                    checks.append(dict(step=step, failed=bool(FAIL_OUT.search(o)), pytest="pytest" in cmd))
                else:
                    reads += [dict(step=step, file=norm_path(m.group(1)), start=int(m.group(2)), end=int(m.group(3)))
                              for m in RANGE1.finditer(cmd)]
                    reads += [dict(step=step, file=norm_path(m.group(3)), start=int(m.group(1)), end=int(m.group(2)))
                              for m in RANGE2.finditer(cmd)]
                    reads += [dict(step=step, file=norm_path(m.group(1)), start=1, end=10 ** 6) for m in WHOLE.finditer(cmd)]
            broken_streak = broken_streak + 1 if broken else 0
            max_broken_streak = max(max_broken_streak, broken_streak)
    applied = [e for e in edits if e["status"] == "applied"]
    last_edit = max((e["step"] for e in applied), default=None)
    after = [k for k in checks if last_edit is not None and k["step"] > last_edit]
    return dict(edits=edits, reads=reads, n_checks=len(checks), checks_after_last_edit=len(after),
                last_check_failed=(after[-1]["failed"] if after else None), summaries=summaries,
                broken_calls=sum(1 for e in edits if e["status"] == "broken"), max_broken_streak=max_broken_streak,
                submitted=submitted, steps=step)


def load_tasks(archive, extra=()):
    tasks = {}
    for p in list(extra) + glob.glob(os.path.join(archive, "*", "tasks*.jsonl")) + glob.glob(
            os.path.join(archive, "*", "synth_data", "tasks*.jsonl")):
        for line in open(p, encoding="utf-8"):
            try:
                t = json.loads(line)
            except ValueError:
                continue
            tid = t.get("instance_id")
            if tid and t.get("patch") and tid not in tasks:
                tasks[tid] = dict(gold=gold_of(t["patch"]), vague=vague(t.get("problem_statement", "")),
                                  n_f2p=len(t.get("FAIL_TO_PASS") or []) if isinstance(t.get("FAIL_TO_PASS"), list) else None,
                                  statement_words=len((t.get("problem_statement") or "").split()))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "research", "loop", "runs.jsonl.gz"))
    ap.add_argument("--extra-tasks", default="C:/dev/g4-dl/comp_tasks/tasks.jsonl",
                    help="comma-separated task files with gold patches (the competition's public tasks.jsonl)")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.archive, "*"))
                  if os.path.isfile(os.path.join(d, "calls.jsonl.gz")) and os.path.isfile(os.path.join(d, "rows.jsonl"))
                  and "12b" not in os.path.basename(d) and not os.path.basename(d).startswith("l1"))
    tasks = load_tasks(a.archive, [p for p in a.extra_tasks.split(",") if p and os.path.isfile(p)])
    per_archive = {}
    for d in dirs:
        cnt = collections.defaultdict(lambda: [0, 0])
        for line in open(os.path.join(d, "rows.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r.get("id") and "resolved" in r and not r.get("crash"):
                cnt[r["id"]][0] += bool(r.get("resolved"))
                cnt[r["id"]][1] += 1
        per_archive[d] = cnt
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n_out = 0
    with gzip.open(a.out, "wt", encoding="utf-8") as fout:
        for d in dirs:
            prior = collections.defaultdict(lambda: [0, 0])
            for other, cnt in per_archive.items():
                if other != d:
                    for t, (s, n) in cnt.items():
                        prior[t][0] += s
                        prior[t][1] += n
            rows = {}
            for line in open(os.path.join(d, "rows.jsonl"), encoding="utf-8"):
                r = json.loads(line)
                if r.get("id"):
                    rows[r.get("run_id") or (r.get("arm"), r["id"])] = r
            obs, runs = {}, collections.defaultdict(list)
            with gzip.open(os.path.join(d, "calls.jsonl.gz"), "rt", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    for m in c.get("messages") or []:
                        if m.get("role") == "tool":
                            obs[m.get("tool_call_id")] = str(m.get("content", ""))
                    first_user = next((m for m in c.get("messages") or [] if m.get("role") == "user"), {})
                    resp = c.get("response") if isinstance(c.get("response"), dict) else {}
                    runs[c.get("run_id") or (c.get("arm"), c.get("task"))].append(dict(
                        t=c["t_start"], tcs=resp.get("tool_calls") or [],
                        summary=str(first_user.get("content", "")).startswith(SUMMARY)))
            for key, calls in runs.items():
                r = rows.get(key)
                if not r:
                    continue
                calls.sort(key=lambda x: x["t"])
                s, n = prior.get(r["id"], (0, 0))
                task = tasks.get(r["id"], {})
                rec = dict(archive=os.path.basename(d), arm=r.get("arm"), task=r["id"], run_id=r.get("run_id"),
                           resolved=bool(r.get("resolved")), err=str(r.get("err") or ""), exit=r.get("exit"),
                           patch_chars=r.get("patch_chars"), tool_calls=r.get("tool_calls"), agent_s=r.get("agent_s"),
                           crash=bool(r.get("crash")), prior=(s / n if n >= 4 else None), prior_runs=n,
                           gold=task.get("gold"), vague=task.get("vague"), statement_words=task.get("statement_words"),
                           n_f2p=task.get("n_f2p"))
                rec.update(parse_run(calls, obs))
                fout.write(json.dumps(rec) + "\n")
                n_out += 1
    print(f"{n_out} runs from {len(dirs)} archives -> {a.out}; gold patches known for {len(tasks)} tasks")


if __name__ == "__main__":
    main()
