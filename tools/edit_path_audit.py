"""Which edit path survives Gemma's tool-call corruption better: the harness's edit_file or our edit-lines skill?

Every archived run is classed by the edit tool it used (edit_file vs run_skill_script edit-lines; runs using both or
neither are skipped). An edit attempt is broken when the call arrived without its required arguments (edit_file:
"mandatory input parameters"; run_skill_script: INVALID_ARGUMENTS / SKILL_NOT_FOUND). Task difficulty comes from all
OTHER archives' runs of the task (leave-one-archive-out; l1 audits and 12B runs excluded), hard <= 30%.
Per family and band: runs, broken share of edit attempts, P(broken | previous attempt broken), runs with a streak of
>= 3 broken attempts, and solve rates of runs with and without such a streak.

Usage: python tools/edit_path_audit.py [--archive C:/dev/g4-rollouts]
"""
import argparse
import collections
import glob
import gzip
import json
import os


def band(p):
    if p is None:
        return "unknown"
    return "hard" if p <= 0.30 else ("upper-mid" if p <= 0.60 else "easier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    dirs = sorted(d for d in glob.glob(os.path.join(a.archive, "*")) if os.path.isfile(os.path.join(d, "calls.jsonl.gz"))
                  and os.path.isfile(os.path.join(d, "rows.jsonl")) and "12b" not in d and not os.path.basename(d).startswith("l1"))
    per_archive = {}
    for d in dirs:
        cnt = collections.defaultdict(lambda: [0, 0])
        for l in open(os.path.join(d, "rows.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r.get("id") and "resolved" in r and not r.get("crash"):
                cnt[r["id"]][0] += bool(r.get("resolved"))
                cnt[r["id"]][1] += 1
        per_archive[d] = cnt
    stats = collections.defaultdict(lambda: collections.Counter())
    for d in dirs:
        prior = collections.defaultdict(lambda: [0, 0])
        for other, cnt in per_archive.items():
            if other != d:
                for t, (s, n) in cnt.items():
                    prior[t][0] += s
                    prior[t][1] += n
        # runs are keyed by run_id; archives from before 24 Oct have none, and there each arm ran each task once
        rows = {}
        for l in open(os.path.join(d, "rows.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r.get("id"):
                rows[r.get("run_id") or (r.get("arm"), r["id"])] = r
        obs, runs = {}, collections.defaultdict(list)
        with gzip.open(os.path.join(d, "calls.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                for m in c.get("messages") or []:
                    if m.get("role") == "tool":
                        obs[m.get("tool_call_id")] = str(m.get("content", ""))
                resp = c.get("response") if isinstance(c.get("response"), dict) else {}
                runs[c.get("run_id") or (c.get("arm"), c.get("task"))].append((c["t_start"], resp.get("tool_calls") or []))
        for rid, cs in runs.items():
            r = rows.get(rid)
            if not r:
                continue
            cs.sort(key=lambda x: x[0])
            attempts = []                                  # (family, broken) per edit attempt, in order
            for _, tcs in cs:
                for tc in tcs:
                    name, o = tc["function"]["name"], obs.get(tc["id"], "")
                    if name == "edit_file":
                        attempts.append(("edit_file", "mandatory input parameters" in o))
                    elif name == "run_skill_script":
                        broken = "INVALID_ARGUMENTS" in o or "SKILL_NOT_FOUND" in o
                        raw = tc["function"].get("arguments") or ""
                        if broken or '"text"' in raw or '"delete"' in raw:
                            attempts.append(("edit-lines skill", broken))
            fams = {f for f, _ in attempts}
            if len(fams) != 1:
                continue
            fam = fams.pop()
            s, n = prior.get(r["id"], (0, 0))
            b = band(s / n if n >= 4 else None)
            st = stats[(fam, b)]
            st["runs"] += 1
            st["attempts"] += len(attempts)
            st["broken"] += sum(x for _, x in attempts)
            for (_, p), (_, q) in zip(attempts, attempts[1:]):
                if p:
                    st["after_broken"] += 1
                    st["broken_after_broken"] += q
            run_streak = cur = 0
            for _, x in attempts:
                cur = cur + 1 if x else 0
                run_streak = max(run_streak, cur)
            key = "streak" if run_streak >= 3 else "clean"
            st[key + "_runs"] += 1
            st[key + "_solved"] += bool(r.get("resolved"))
    print(f"{'family':17s} {'band':10s} {'runs':>5s} {'broken':>8s} {'P(brk|brk)':>10s} {'streak>=3':>10s} "
          f"{'solve: streak':>14s} {'solve: clean':>13s}")
    for fam in ("edit_file", "edit-lines skill"):
        for b in ("hard", "upper-mid", "easier", "unknown"):
            st = stats.get((fam, b))
            if not st or not st["runs"]:
                continue
            pb = st["broken_after_broken"] / st["after_broken"] if st["after_broken"] else 0
            ss = f"{st['streak_solved']}/{st['streak_runs']}" if st["streak_runs"] else "-"
            sc = f"{st['clean_solved']}/{st['clean_runs']}"
            print(f"{fam:17s} {b:10s} {st['runs']:5d} {st['broken'] / max(st['attempts'], 1):8.0%} {pb:10.0%} "
                  f"{st['streak_runs'] / st['runs']:10.0%} {ss:>14s} {sc:>13s}")


if __name__ == "__main__":
    main()
