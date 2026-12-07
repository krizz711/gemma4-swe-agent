"""Pick the converted Open-SWE-Traces runs to train on: ONE run per task and at most --per-repo runs per repo.

Open-SWE-Traces holds several resolved DeepSeek runs for many tasks; the assembler would keep whichever comes first.
Here each task keeps its run with the FEWEST tool calls (ties: more reasoned steps, then input order), because quick
commitment is what Gemma lacks (29% of its runs end without a patch). Repos are then capped, keeping each repo's
shortest runs, so a few big repos (getmoto/moto) do not dominate; --max fills a total budget round-robin over repos
(every repo's shortest run first, then every repo's second, ...), so a cap keeps the repo spread.
--max-est-tokens N (for assemble_sft --whole-only): skip runs whose estimated rendered length (characters of the
messages / --chars-per-token) exceeds N, so each task keeps a run that can be trained WHOLE, finish included. The
estimate only steers the choice; the assembler's exact render is the gate.
Streams the input twice (summaries, then the chosen lines), so the 5,000-run file never sits in memory.
Usage: python tools/teacher/select_os.py research/teacher/converted_os_ds.jsonl --out research/teacher/os_ds_sel.jsonl
       [--per-repo 20] [--max 2000] [--max-est-tokens 16000 --chars-per-token 3.3]
"""
import argparse
import collections
import json


def n_calls(r):
    return sum(1 for m in r["messages"] if m["role"] == "assistant" and m.get("tool_calls"))


def n_reasoned(r):
    return sum(1 for m in r["messages"] if m.get("reasoning_source") == "teacher")


def repo_of(r):
    return r.get("repo") or r["instance_id"].rsplit("-", 1)[0]


def quartiles(xs):
    xs = sorted(xs)
    return [xs[int(len(xs) * q)] for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if xs else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-repo", type=int, default=20)
    ap.add_argument("--max", type=int, default=0, help="total cap, filled round-robin over repos (0 = no cap)")
    ap.add_argument("--max-est-tokens", type=int, default=0, help="skip runs estimated longer than this (0 = off)")
    ap.add_argument("--chars-per-token", type=float, default=3.3)
    ap.add_argument("--per-task", type=int, default=1,
                    help="keep up to K different runs of a task (fewest calls first): more than one way to finish it")
    a = ap.parse_args()
    best, n_runs, too_long = {}, 0, 0
    for i, line in enumerate(open(a.inp, encoding="utf-8")):
        r = json.loads(line)
        n_runs += 1
        est = len(json.dumps(r["messages"], ensure_ascii=False)) / a.chars_per_token
        if a.max_est_tokens and est > a.max_est_tokens:
            too_long += 1
            continue
        key = (n_calls(r), -n_reasoned(r), i)
        runs = best.setdefault(r["instance_id"], [])
        runs.append((key, dict(repo=repo_of(r), est=int(est), files=len(r.get("fix_files") or []))))
        runs.sort(key=lambda x: x[0])
        del runs[a.per_task:]
    by_repo = collections.defaultdict(list)
    for runs in best.values():
        for key, s in runs:
            by_repo[s["repo"]].append((key, s))
    queues = [sorted(rows, key=lambda x: x[0])[:a.per_repo] for _, rows in sorted(by_repo.items())]
    keep = []
    for rnd in range(a.per_repo):        # round-robin over repos (each repo's shortest runs first) up to --max
        for q in queues:
            if rnd < len(q) and (not a.max or len(keep) < a.max):
                keep.append(q[rnd])
    lines = {key[2] for key, _ in keep}
    with open(a.out, "w", encoding="utf-8") as fh:              # input order: deterministic output
        for i, line in enumerate(open(a.inp, encoding="utf-8")):
            if i in lines:
                fh.write(line if line.endswith("\n") else line + "\n")
    calls = [key[0] for key, _ in keep]
    print(f"{n_runs} runs ({too_long} estimated too long) -> {len(best)} tasks -> {len(keep)} runs kept "
          f"({len({s['repo'] for _, s in keep})} repos, cap {a.per_repo}, up to {a.per_task} per task); "
          f"reasoned steps {sum(-k[1] for k, _ in keep)}")
    print(f"  calls p10/25/50/75/90 {quartiles(calls)} | est tokens {quartiles([s['est'] for _, s in keep])}")
    print(f"  fix files per run: {dict(sorted(collections.Counter(min(s['files'], 4) for _, s in keep).items()))} (4 = 4+)")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
