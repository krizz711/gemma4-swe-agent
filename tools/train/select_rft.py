"""Pick the runs for speed-filtered RFT from archived collection runs, with a repo-level held-out split.

For each training task, keep its K fastest SOLVED runs (fewest model calls, then earliest first edit): Gemma's own
correct behaviour, minus its detours. Repos are split by a stable hash, so the held-out repos never appear in training
and can measure generalisation to unseen repos (the hidden test repos are not the training ones).

Writes into OUT/:
  rows_selected.jsonl  every row of the inputs, with `resolved` true ONLY for the selected runs: pass it to
                       render_sft.py --only-resolved --rows OUT/rows_selected.jsonl
  train_tasks.txt, heldout_tasks.txt, manifest.json

Usage: python tools/train/select_rft.py C:/dev/g4-rollouts/g4-r3-5050-p1 [...] --out research/rft/v1 [--k 1] [--holdout 0.2]
"""
import argparse
import collections
import sys
import gzip
import hashlib
import json
import re
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from activity_time import activity  # noqa: E402


def repo_of(task_id):
    """reb_<owner>__<repo>_<n> and syn_pr_<repo>_<nnnn> -> a repo key."""
    m = re.match(r"reb_(.+)_\d+$", task_id) or re.match(r"syn_pr_(.+)_\d+$", task_id) or re.match(r"syn_(.+)_\d+$", task_id)
    return m.group(1) if m else task_id.rsplit("_", 1)[0]


def applied_activity(resp, obs):
    """activity() with an edit counted only when a file changed. edit_lines also answers show requests (a read), refuses
    edits that would break the file, and the skill runner rejects malformed calls, all as ordinary tool results (audit
    28 Oct: the "keeps iterating" order of RFT2/RFT3 partly rewarded refused edits)."""
    act = activity(resp)
    if act != "edit":
        return act
    tc = ((resp or {}).get("tool_calls") or [{}])[0]
    o = obs.get(tc.get("id"), "")
    if "Replaced lines" in o or "Created " in o:
        return "edit"
    if re.search(r"lines \d+-\d+ of \d+:", o):
        return "read"
    if tc.get("function", {}).get("name") in ("edit_file", "write_file") and o and '"status": "error"' not in o:
        return "edit"
    return "failed_edit"


def held_out(repo, frac):
    return int(hashlib.sha1(repo.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=1, help="fastest solved runs kept per task")
    ap.add_argument("--holdout", type=float, default=0.2, help="share of repos held out of training")
    ap.add_argument("--order", choices=["calls", "understand"], default="calls",
                    help="calls: fewest model calls (RFT1). understand: fewest reads+searches before the first edit, then "
                         "earliest first edit, then MORE re-edits; total calls last (fewest-calls picks runs that iterate "
                         "less, 1.2 vs 2.5 re-edits, while iterating predicts solving on medium/hard tasks)")
    ap.add_argument("--only", default="", help="file of task ids: select runs on these tasks only (e.g. "
                                                  "research/splits/mh_train_v1.txt, the medium/hard training tasks)")
    a = ap.parse_args()
    only = set(Path(a.only).read_text().split()) if a.only else None
    rows, stats, no_calls = [], {}, 0
    for d in map(Path, a.dirs):
        calls, obs = collections.defaultdict(list), {}
        with gzip.open(d / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                for m in c.get("messages") or []:   # each tool result comes back in the next request's history
                    if m.get("role") == "tool" and m.get("tool_call_id"):
                        obs[m["tool_call_id"]] = str(m.get("content", ""))
                if c.get("run_id") and c.get("ok"):
                    calls[c["run_id"]].append((float(c["t_start"]), c.get("response")))
        for line in open(d / "rows.jsonl", encoding="utf-8"):
            r = json.loads(line)
            # One run = (archive, run_id): arm/task names repeat across archives (audit 28 Oct)
            r["_key"] = (d.name, r.get("run_id") or f"{r['arm']}|{r['id']}")
            resp = [x for _, x in sorted(calls.get(r.get("run_id"), []), key=lambda t: t[0])]
            rows.append(r)
            if not resp:   # no recorded calls: no evidence to rank on, and nothing to render (never a free "0 calls")
                no_calls += bool(r.get("resolved"))
                continue
            cs = [applied_activity(x, obs) for x in resp]
            tool = [x for x in cs if x != "text"]
            fe = next((k for k, x in enumerate(tool) if x == "edit"), None)
            pre = tool[:fe] if fe is not None else tool
            n_calls, first_edit = len(cs), (fe if fe is not None else 99)
            re_edits = (tool.count("edit") - 1) if fe is not None else 0
            if a.order == "calls":
                stats[r["_key"]] = (n_calls, first_edit)
            else:
                stats[r["_key"]] = (pre.count("read") + pre.count("search"), first_edit, -re_edits, n_calls)
    repos = sorted({repo_of(r["id"]) for r in rows})
    hold = {rp for rp in repos if held_out(rp, a.holdout)}
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["id"]].append(r)
    selected = set()
    for tid, rs in by_task.items():
        if repo_of(tid) in hold or (only is not None and tid not in only):
            continue
        solved = sorted((r for r in rs if r.get("resolved") and r["_key"] in stats), key=lambda r: stats[r["_key"]])
        selected |= {r["_key"] for r in solved[:a.k]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows_selected.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            key = r.pop("_key")
            f.write(json.dumps(dict(r, resolved=key in selected, resolved_orig=bool(r.get("resolved")), archive=key[0])) + "\n")
            r["_key"] = key
    train = sorted(t for t in by_task if repo_of(t) not in hold)
    held = sorted(t for t in by_task if repo_of(t) in hold)
    (out / "train_tasks.txt").write_text("\n".join(train) + "\n", encoding="utf-8", newline="\n")
    (out / "heldout_tasks.txt").write_text("\n".join(held) + "\n", encoding="utf-8", newline="\n")
    pick = lambda k: stats[k][-1] if a.order == "understand" else stats[k][0]
    sel_calls = [pick(s) for s in selected]
    all_solved = [pick(r["_key"]) for r in rows if r.get("resolved") and r["_key"] in stats and repo_of(r["id"]) not in hold]
    man = dict(inputs=a.dirs, k=a.k, order=a.order, holdout=a.holdout, repos=len(repos), heldout_repos=len(hold),
               train_tasks=len(train), heldout_tasks=len(held), selected_runs=len(selected),
               solved_runs_without_calls_excluded=no_calls,
               train_tasks_with_a_solve=sum(1 for t in train if any(r.get("resolved") for r in by_task[t])),
               heldout_tasks_with_a_solve=sum(1 for t in held if any(r.get("resolved") for r in by_task[t])),
               mean_calls_selected=round(sum(sel_calls) / max(1, len(sel_calls)), 1),
               mean_calls_all_solved_train=round(sum(all_solved) / max(1, len(all_solved)), 1))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
