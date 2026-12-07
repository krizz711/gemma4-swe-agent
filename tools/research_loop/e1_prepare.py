"""E1 preparation: pick the runs to replay against the real tests and extract each one's applied edits, in order.

Population: the v11 line (v11, v11a-f) and v14 on hard + medium tasks (solve rate <= 60% over the other archives),
failed runs with a non-empty patch, plus a seeded sample of resolved runs from the same population as the replay
sanity check (each must resolve again). A run is replayable when every file change went through edit-lines,
edit_file or write_file; runs that also ran a command that can change the repository (shell redirects, sed -i, git
checkout/restore/stash/apply, mv, rm, cp, patch) are excluded and counted. Each kept run carries its applied edit calls
exactly as recorded (tool name + arguments), its original outcome, patch size and failure category.

Usage: python tools/research_loop/e1_prepare.py [--resolved-sample 40] [--out research/loop/e1_replays.jsonl]
Writes the replay file and research/splits/e1_tasks.txt (one task id per line).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from classify import classify  # noqa: E402

ARCHIVE = "C:/dev/g4-rollouts"
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
# Commands that can change repository files. Python scripts that write files are not listed (most write /tmp); a
# replay that missed such a change shows up as a patch-size mismatch and is dropped from the analysis.
MUTATES = re.compile(r"(?<![<>2&])>>?\s*(?!/tmp|/dev/|&)[\w./-]+|sed -i|\bgit\s+(checkout|restore|stash|apply|reset|mv|rm)\b|"
                     r"(^|[;&|]\s*)(mv|rm|cp|patch|truncate|tee)\s+(?![^;&|]*^)(?!(-\w+\s+)*/tmp)")


def lineage(arm):
    a = str(arm)
    return "v11" if a == "v11" or (a.startswith("v11") and len(a) == 4) else ("v14" if a == "v14" else None)


def band(p):
    return None if p is None else ("hard" if p <= 0.30 else "medium" if p <= 0.60 else "easy")


def args_of(tc):
    try:
        a = json.loads(tc["function"].get("arguments") or "{}")
    except ValueError:
        a = {}
    return a if isinstance(a, dict) else {}


def applied_calls(calls, obs):
    """(edit calls as [name, args], reason the run is not replayable or None)."""
    out = []
    for c in calls:
        for tc in c["tcs"]:
            name, a, o = tc["function"]["name"], args_of(tc), obs.get(tc["id"], "")
            if name == "run_skill_script":
                inner = a.get("args") if isinstance(a.get("args"), dict) else {}
                if ("text" in inner or "delete" in inner) and ("Replaced lines" in o or "Created" in o):
                    out.append(["run_skill_script", {"skill_name": "edit-lines", "file_path": "scripts/edit_lines.py",
                                                     "args": inner}])
            elif name == "edit_file" and '"status": "ok"' in o:
                out.append(["edit_file", {k: a[k] for k in ("filepath", "old_string", "new_string", "allow_multiple") if k in a}])
            elif name == "write_file" and '"status": "ok"' in o:
                fp = str(a.get("filepath", ""))
                if not fp.startswith("/tmp"):
                    out.append(["write_file", {"filepath": fp, "content": a.get("content", "")}])
            elif name == "run_command":
                cmd = a.get("command", "") or ""
                if MUTATES.search(cmd):
                    return out, "command may change files: " + cmd[:80].replace("\n", " ")
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolved-sample", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "loop", "e1_replays.jsonl"))
    a = ap.parse_args()
    runs = [json.loads(l) for l in gzip.open(os.path.join(ROOT, "research", "loop", "runs.jsonl.gz"), "rt", encoding="utf-8")]
    want_failed, want_resolved = {}, []
    for r in runs:
        if not lineage(r["arm"]) or not r["gold"] or band(r["prior"]) not in ("hard", "medium") or not (r["patch_chars"] or 0):
            continue
        key = (r["archive"], r["run_id"] or f"{r['arm']}|{r['task']}")
        if r["resolved"]:
            want_resolved.append(key)
        else:
            want_failed[key] = r
    rng = random.Random(31)
    sample = set(rng.sample(sorted(want_resolved), min(a.resolved_sample, len(want_resolved))))
    by_key = {(r["archive"], r["run_id"] or f"{r['arm']}|{r['task']}"): r for r in runs}
    wanted = set(want_failed) | sample
    by_archive = collections.defaultdict(set)
    for arch, rid in wanted:
        by_archive[arch].add(rid)
    out, skipped = [], collections.Counter()
    for arch, rids in sorted(by_archive.items()):
        obs, runs_calls = {}, collections.defaultdict(list)
        with gzip.open(os.path.join(ARCHIVE, arch, "calls.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                key = c.get("run_id") or f"{c.get('arm')}|{c.get('task')}"
                if key not in rids:
                    continue
                for m in c.get("messages") or []:
                    if m.get("role") == "tool":
                        obs[m.get("tool_call_id")] = str(m.get("content", ""))
                resp = c.get("response") if isinstance(c.get("response"), dict) else {}
                runs_calls[key].append(dict(t=c["t_start"], tcs=resp.get("tool_calls") or []))
        for rid in sorted(rids):
            r = by_key[(arch, rid)]
            calls = sorted(runs_calls.get(rid, []), key=lambda x: x["t"])
            edits, why = applied_calls(calls, obs)
            if why or not edits:
                skipped[("resolved" if r["resolved"] else "failed", "shell/command edits" if why else "no applied edits")] += 1
                continue
            cat = None if r["resolved"] else classify(r)[0]
            out.append(dict(rep_id=f"{arch}:{rid}", kind="replay", task=r["task"], archive=arch, arm=r["arm"],
                            band=band(r["prior"]), prior=r["prior"], orig_resolved=r["resolved"],
                            orig_patch_chars=r["patch_chars"], orig_exit=r["exit"], category=cat,
                            last_check_failed=r.get("last_check_failed"), checks_after_last_edit=r.get("checks_after_last_edit"),
                            vague=r.get("vague"), edits=edits))
    tasks = sorted({o["task"] for o in out})
    golds = [dict(rep_id=f"gold:{t}", kind="gold", task=t) for t in tasks]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for o in golds + out:
            f.write(json.dumps(o) + "\n")
    with open(os.path.join(ROOT, "research", "splits", "e1_tasks.txt"), "w", newline="\n") as f:
        f.write("\n".join(tasks) + "\n")
    n_fail = sum(1 for o in out if not o["orig_resolved"])
    print(f"replays: {n_fail} failed + {len(out) - n_fail} resolved (sanity) on {len(tasks)} tasks, + {len(golds)} gold references")
    print("skipped:", dict(skipped))
    print("failed replays by band:", dict(collections.Counter(o["band"] for o in out if not o["orig_resolved"])),
          "| by category:", dict(collections.Counter(o["category"] for o in out if not o["orig_resolved"])))
    print("task prefixes:", dict(collections.Counter(t.split("_")[0] for t in tasks)))


if __name__ == "__main__":
    main()
