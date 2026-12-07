# Usage: python -I tools/vs_cf.py [C:/dev/g4-rollouts]
"""Every archived agent vs cf on the SAME tasks, by difficulty (medium / hard).

Difficulty of a task = solve rate over runs of OTHER bundles (neither cf nor the challenger), so the band split
cannot favour either side. Bands: never (0 solves, >= 4 runs), hard (0 < p <= 0.30), medium (0.30 < p <= 0.70),
easy (> 0.70), unknown (< 4 runs).

Two kinds of comparison:
  paired  = challenger and cf in the SAME notebook session (same server, same tasks, interleaved)
  cross   = different sessions on the same tasks (session effects: server speed, LoRA-enabled server, sandbox)
Rates are per try (solves / tries), because sessions have different numbers of tries.
"""
import collections
import glob
import json
import os
import sys

ARCH = sys.argv[1] if len(sys.argv) > 1 else "C:/dev/g4-rollouts"
SKIP = ("l1", "g4-12b-exam", "g4-e1-replay", "pilot_rollout", "v7_smoke", "v8_smoke")
L2 = {"l2_v0": "v0", "l2_v1": "v1", "l2_v1b": "v1b", "l2_v2": "v2", "l2_v3": "v3"}
OLD_SANDBOX = {"arms_pub4", "exam_lora_r2", "exam_v10_v8", "exam_v8_v7b", "g4-a3-puba", "g4-ad-exam", "g4-ad-pub",
               "g4-big-exam", "g4-big-pub-r1", "g4-big-pub-r2", "lora_r1", "v10_vs_v8", "v7b_vs_cf", "v8_vs_v7b",
               "v9_vs_v8", "g4-sa-exam", "g4-rollout-cf-r1", "g4-rollout-v8-r2"} | set(L2)
LORA_SERVER = {"g4-medium-test-a", "g4-medium-test-b", "lora_r1", "exam_lora_r2", "g4-ad-exam", "g4-ad-pub",
               "g4-a3-puba"}


def family(sess, arm):
    if sess in L2:
        return L2[sess]
    if sess == "g4-rollout-cf-r1":
        return "cf@0.8"
    if sess == "g4-rollout-v8-r2":
        return "v8@0.8"
    if sess == "lora_r1":
        return {"base": "cf", "e1": "cf+lora_r1e1", "fin": "cf+lora_r1"}[arm]
    if sess == "g4-sa-exam":
        return "superagent"
    if arm == "cft1":
        return "cf-t1"
    if arm in ("a3b",):
        return "a3"
    for base in ("v11", "v8"):
        if arm and arm.startswith(base) and len(arm) == len(base) + 1 and arm[-1] in "abcdef":
            return base
    return arm


runs = []   # (session, family, task, solved, timeout)
for p in sorted(glob.glob(os.path.join(ARCH, "*", "rows.jsonl"))):
    sess = os.path.basename(os.path.dirname(p))
    if sess.startswith(SKIP) or sess in SKIP:
        continue
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("id") or "resolved" not in r or r.get("crash"):
            continue
        if "Sandbox execution error" in str(r.get("err")):   # our setup failed (TPU pilot), not an agent outcome
            continue
        runs.append((sess, family(sess, r.get("arm")), r["id"], bool(r.get("resolved")),
                     "timeout" in str(r.get("err")).lower()))

by_task = collections.defaultdict(list)
for x in runs:
    by_task[x[2]].append(x)


def band(task, exclude):
    rs = [x for x in by_task[task] if x[1] not in exclude and not x[1].startswith("cf")]
    n = len(rs)
    if n < 4:
        return "unknown"
    p = sum(x[3] for x in rs) / n
    return "never" if p == 0 else "hard" if p <= 0.30 else "medium" if p <= 0.70 else "easy"


cf_sessions = sorted({x[0] for x in runs if x[1] == "cf"})
cf_tasks = {x[2] for x in runs if x[1] == "cf"}
fams = sorted({x[1] for x in runs if x[2] in cf_tasks and x[1] not in ("cf", "cf@0.8")})
print("cf sessions:", cf_sessions, "| cf tasks:", len(cf_tasks), "| cf runs:", sum(x[1] == "cf" for x in runs))
print()
hdr = f"{'challenger':14} {'kind':6} {'sessions':44} {'band':7} {'tasks':>5} {'chal':>11} {'cf':>11} {'diff':>6} {'W/L':>6}"
print(hdr)
print("-" * len(hdr))
summary = []  # (family, kind, band, tasks, chal solved, chal tries, cf solved, cf tries, wins, losses)
for fam in fams:
    for kind in ("paired", "cross"):
        rows = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))  # band -> task -> [cs, cn, fs, fn]
        sess_used = set()
        for t in cf_tasks:
            ch = [x for x in by_task[t] if x[1] == fam]
            cf = [x for x in by_task[t] if x[1] == "cf"]
            if not ch or not cf:
                continue
            if kind == "paired":
                common = {x[0] for x in ch} & {x[0] for x in cf}
                ch = [x for x in ch if x[0] in common]
                cf = [x for x in cf if x[0] in common]
            else:
                common = {x[0] for x in ch} & {x[0] for x in cf}
                ch = [x for x in ch if x[0] not in common]
                cf = [x for x in cf if x[0] not in common]
                # same sandbox family only
                ch_old = {x[0] in OLD_SANDBOX for x in ch}
                cf_old = {x[0] in OLD_SANDBOX for x in cf}
                if not ch or not cf:
                    continue
                keep = ch_old & cf_old
                ch = [x for x in ch if (x[0] in OLD_SANDBOX) in keep]
                cf = [x for x in cf if (x[0] in OLD_SANDBOX) in keep]
            if not ch or not cf:
                continue
            b = band(t, {fam})
            v = rows[b][t]
            v[0] += sum(x[3] for x in ch); v[1] += len(ch); v[2] += sum(x[3] for x in cf); v[3] += len(cf)
            sess_used |= {x[0] for x in ch} | {x[0] for x in cf}
        for b in ("hard", "medium", "never", "easy", "unknown"):
            if b not in rows:
                continue
            tasks = rows[b]
            cs = sum(v[0] for v in tasks.values()); cn = sum(v[1] for v in tasks.values())
            fs = sum(v[2] for v in tasks.values()); fn = sum(v[3] for v in tasks.values())
            w = sum(1 for v in tasks.values() if v[0] / v[1] > v[2] / v[3])
            l = sum(1 for v in tasks.values() if v[0] / v[1] < v[2] / v[3])
            d = cs / cn - fs / fn
            sess = ",".join(sorted(sess_used))[:44]
            print(f"{fam:14} {kind:6} {sess:44} {b:7} {len(tasks):5d} {cs:4d}/{cn:<3d}{cs / cn:4.0%} {fs:4d}/{fn:<3d}{fs / fn:4.0%} "
                  f"{d * 100:+5.0f}p {w:2d}/{l:<2d}")
            summary.append((fam, kind, b, len(tasks), cs, cn, fs, fn, w, l))
