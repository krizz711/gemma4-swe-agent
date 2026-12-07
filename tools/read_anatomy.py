"""Where the reading before the first edit goes, per arm: discovery, hesitation, never-edited runs, re-reads.

In the v11 medium test, reading before the first edit was 24.9% of model time, but only 13% of that reading came before
the run first saw the region it later edited (median: seen at tool call 3, first edit at call 15); 50% came after,
37% in runs that never edited, and 40% were re-reads (>= half the lines already read in the run), 18 of those 47 minutes
after a harness summary had dropped the earlier read from the context. No response held more than one tool call.

Reads: run_command nl -ba / sed -n / cat / head / tail (not searches, scripts or checks), edit-lines show mode, and the
context skill (its range comes from the '== NAME in FILE lines S-E' header it prints).
Usage: python tools/read_anatomy.py RUN_DIR [RUN_DIR ...]   (dirs holding calls.jsonl.gz and rows.jsonl)
"""
import collections
import gzip
import json
import re
import statistics as st
import sys

SUMMARY = "The following is a conversation history between a user and an AI"
SCRIPT = re.compile(r"python3?\s+(-c\b|-\s*<<|<<|/tmp/|-m pytest)|pytest|cat\s*>+\s*/tmp/|timeout\s+\d+\s+python")
CHECK = re.compile(r"py_compile|git diff|git status")
SEARCH = re.compile(r"\b(git grep|grep|rg|find|ls|git log)\b")
READ = re.compile(r"\b(nl -ba|sed -n|cat|head|tail|awk|git show)\b")
RANGE1 = re.compile(r"(?:nl -ba|cat -n|cat)\s+(\S+?\.\w+)\s*\|\s*sed -n\s*['\"]?(\d+),(\d+)p")
RANGE2 = re.compile(r"sed -n\s*['\"]?(\d+),(\d+)p['\"]?\s+(\S+?\.\w+)")
WHOLE = re.compile(r"(?:^|[;&|]\s*)(?:nl -ba|cat -n|cat)\s+(\S+?\.py)\s*(?:$|[;&])")
CONTEXT_HDR = re.compile(r"^== \S+ in (\S+) lines (\d+)-(\d+)", re.M)


def norm(p):
    p = p.strip("'\"")
    for pre in ("/workspace/", "./"):
        if p.startswith(pre):
            p = p[len(pre):]
    return p


def args_of(tc):
    try:
        a = json.loads(tc["function"].get("arguments") or "{}")
    except ValueError:
        a = {}
    return a if isinstance(a, dict) else {}


def as_int(x, default):
    try:
        return int(str(x).strip())
    except ValueError:
        return default


def read_ranges(tc, obs):
    """(is_read, [(file, lo, hi)]) for one tool call."""
    a, name = args_of(tc), tc["function"]["name"]
    if name == "run_skill_script":
        inner = a.get("args") if isinstance(a.get("args"), dict) else {}
        o = obs.get(tc["id"], "")
        if "text" in inner or "delete" in inner or "INVALID_ARGUMENTS" in o or "SKILL_NOT_FOUND" in o:
            return False, []
        if "symbol" in inner:                                   # context skill
            return True, [(norm(m.group(1)), int(m.group(2)), int(m.group(3))) for m in CONTEXT_HDR.finditer(o)]
        if inner.get("file"):                                   # edit-lines show mode
            s = as_int(inner.get("start"), 1)
            return True, [(norm(str(inner["file"])), s, as_int(inner.get("end", s), s))]
        return False, []
    if name == "run_command":
        cmd = a.get("command", "") or ""
        if SCRIPT.search(cmd) or CHECK.search(cmd) or SEARCH.search(cmd) or not READ.search(cmd):
            return False, []
        out = [(norm(m.group(1)), int(m.group(2)), int(m.group(3))) for m in RANGE1.finditer(cmd)]
        out += [(norm(m.group(3)), int(m.group(1)), int(m.group(2))) for m in RANGE2.finditer(cmd)]
        out += [(norm(m.group(1)), 1, 10 ** 6) for m in WHOLE.finditer(cmd)]
        return True, out
    return False, []


def first_edit(cs, obs):
    """(index of the call holding the first applied edit, (file, start, end)) or (None, None)."""
    for i, c in enumerate(cs):
        for tc in c["tcs"]:
            inner = args_of(tc).get("args")
            inner = inner if isinstance(inner, dict) else {}
            o = obs.get(tc["id"], "")
            if tc["function"]["name"] == "run_skill_script" and ("text" in inner or "delete" in inner) and (
                    "Replaced lines" in o or "Created" in o):
                s = as_int(inner.get("start"), 0)
                return i, (norm(str(inner.get("file", ""))), s, max(as_int(inner.get("end", s), s), s))
    return None, None


def analyze(arm, runs, obs):
    secs = collections.Counter()
    reread = reread_lost = 0.0
    n_multi = n_resp = 0
    seen_idx, edit_idx = [], []
    for cs in runs.values():
        cs.sort(key=lambda x: x["t"])
        edit_i, region = first_edit(cs, obs)
        seen_at, n_summ, turn = None, 0, 0
        seen = collections.defaultdict(list)                    # file -> [(lo, hi, summaries before that read)]
        for i, c in enumerate(cs):
            if c["summary"]:
                n_summ += 1
                continue
            if not c["tcs"]:
                continue
            n_resp += 1
            n_multi += len(c["tcs"]) > 1
            turn += 1
            if edit_i is not None and i >= edit_i:
                break
            is_read, ranges = read_ranges(c["tcs"][0], obs)
            if not is_read:
                continue
            for f, lo, hi in ranges[:1]:
                span = range(lo, min(hi, lo + 400) + 1)
                hits = [[p for p in seen[f] if p[0] <= ln <= p[1]] for ln in span]
                if sum(1 for h in hits if h) >= 0.5 * len(span):
                    reread += c["dur"]
                    if all(p[2] < n_summ for h in hits if h for p in h):
                        reread_lost += c["dur"]
            for f, lo, hi in ranges:
                seen[f].append((lo, hi, n_summ))
            if edit_i is None:
                k = "run never edited"
            elif seen_at is None:
                k = "before it first saw the region it later edits"
            else:
                k = "AFTER it had seen that region (hesitation)"
            secs[k] += c["dur"]
            if region and seen_at is None and any(f == region[0] and lo <= region[2] + 15 and hi >= region[1] - 15
                                                  for f, lo, hi in ranges):
                seen_at = turn
        if edit_i is not None and seen_at is not None:
            seen_idx.append(seen_at)
            edit_idx.append(sum(1 for c in cs[:edit_i] if c["tcs"] and not c["summary"]) + 1)
    model = sum(c["dur"] for cs in runs.values() for c in cs)
    total = sum(secs.values())
    print(f"\n{arm}: {len(runs)} runs; reading before the first edit {total / 60:.1f} min = {total / model:.1%} of model time")
    for k in ("before it first saw the region it later edits", "AFTER it had seen that region (hesitation)",
              "run never edited"):
        print(f"  {k:48s} {secs[k] / 60:6.1f} min  {secs[k] / max(total, 1e-9):5.1%}")
    print(f"  re-reads {reread / 60:.1f} min ({reread / max(total, 1e-9):.1%}), {reread_lost / 60:.1f} min of them after a "
          f"summary dropped the earlier read")
    if seen_idx:
        print(f"  edit region first seen at tool call {st.median(seen_idx):.0f} (median), first edit at call "
              f"{st.median(edit_idx):.0f}; responses with several tool calls: {n_multi} of {n_resp}")


def main(dirs):
    runs, obs = collections.defaultdict(lambda: collections.defaultdict(list)), {}
    for d in dirs:
        with gzip.open(f"{d}/calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                for m in c.get("messages") or []:
                    if m.get("role") == "tool":
                        obs[m.get("tool_call_id")] = str(m.get("content", ""))
                first_user = next((m for m in c.get("messages") or [] if m.get("role") == "user"), {})
                resp = c.get("response") if isinstance(c.get("response"), dict) else {}
                runs[c["arm"]][c["run_id"]].append(dict(
                    t=c["t_start"], dur=c["dur"] or 0, tcs=resp.get("tool_calls") or [],
                    summary=str(first_user.get("content", "")).startswith(SUMMARY)))
    for arm in sorted(runs):
        analyze(arm, runs[arm], obs)


if __name__ == "__main__":
    main(sys.argv[1:] or ["C:/dev/g4-rollouts/g4-medium-test-a", "C:/dev/g4-rollouts/g4-medium-test-b"])
