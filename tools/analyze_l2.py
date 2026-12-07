"""Analyse an L2 run: per-task outcome, per-call latency/tokens, locate quality, failure taxonomy.

Usage: python tools/analyze_l2.py research/l2_v0
"""
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_locate import changed_lines, is_test_path  # noqa: E402

run = Path(sys.argv[1])
rows = {json.loads(l)["id"]: json.loads(l) for l in (run / "rows.jsonl").read_text().splitlines() if l.strip()}
tasks = {json.loads(l)["instance_id"]: json.loads(l)
         for l in (HERE.parent / "data" / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}

lat, ptok, ctok, all_calls = [], [], [], []
out = []
for iid, row in rows.items():
    tr = json.loads((run / "results" / "traces" / f"trace_{iid}.json").read_text())
    gold_files = {p for p in changed_lines(tasks[iid]["patch"]) if p.endswith(".py") and not is_test_path(p)}
    seq, prev_t, first_edit, gold_read_before_edit, loc_rank = [], None, None, False, None
    errors, max_prompt, think_chars = 0, 0, 0
    for s in tr["steps"]:
        if s.get("source") != "agent":
            continue
        m = s.get("metrics") or {}
        if m.get("prompt_tokens"):
            ptok.append(m["prompt_tokens"]); ctok.append(m.get("completion_tokens", 0))
            max_prompt = max(max_prompt, m["prompt_tokens"])
        think_chars += len(s.get("reasoning_content") or "") + len(s.get("message") or "")
        for c in s.get("tool_calls") or []:
            name, args = c.get("function_name"), c.get("arguments") or {}
            ts = (c.get("extra") or {}).get("timestamp")
            if ts and prev_t:
                lat.append(ts - prev_t)
            obs = (s.get("observation") or {}).get("content") or ""
            oextra = (s.get("observation") or {}).get("extra") or {}
            prev_t = oextra.get("timestamp") or ts
            if '"status": "error"' in obs:
                errors += 1
            seq.append(name)
            if name == "run_skill_script" and loc_rank is None:
                hits = re.findall(r"\d+\. (\S+?):\d+-\d+", obs.replace("\\n", "\n"))
                loc_rank = next((i + 1 for i, p in enumerate(hits) if p in gold_files), 0)
            if name == "read_file" and args.get("filepath") in gold_files and first_edit is None:
                gold_read_before_edit = True
            if name in ("edit_file", "write_file") and first_edit is None:
                first_edit = len(seq)
            all_calls.append(name)
    end = "submitted" if "submit_patch" in seq else ("call-cap" if row.get("tool_calls", 0) >= 28 else
                                                      ("time-cap" if row.get("agent_s", 0) > 470 else "other"))
    out.append(dict(id=iid, ok=row["resolved"], calls=row["tool_calls"], s=row["agent_s"], end=end,
                    first_edit=first_edit, loc_rank=loc_rank, gold_read=gold_read_before_edit,
                    errors=errors, max_prompt=max_prompt, n_gold_files=len(gold_files),
                    first3=",".join(x[:6] for x in seq[:3])))

print(f"{'id':15s} ok calls   s     end        1st_edit loc_rank gold_read err max_prompt first3")
for r in sorted(out, key=lambda r: (not r["ok"], r["id"])):
    print(f"{r['id']:15s} {int(r['ok'])}  {r['calls']:3d}  {r['s']:5.0f}  {r['end']:10s} {str(r['first_edit']):8s} "
          f"{str(r['loc_rank']):8s} {str(r['gold_read']):9s} {r['errors']:3d} {r['max_prompt']:6d}  {r['first3']}")

ok = [r for r in out if r["ok"]]
print(f"\nresolved {len(ok)}/{len(out)}; ends: {Counter(r['end'] for r in out)}")
print("ends among failures:", Counter(r["end"] for r in out if not r["ok"]))
print(f"model-call gap (s): median {st.median(lat):.1f}, mean {st.mean(lat):.1f}, p90 {sorted(lat)[int(.9*len(lat))]:.1f}  (n={len(lat)})")
print(f"prompt tokens: median {st.median(ptok):.0f}, max {max(ptok)}; completion tokens: median {st.median(ctok):.0f}, p90 {sorted(ctok)[int(.9*len(ctok))]}, max {max(ctok)}")
print("tool mix:", Counter(all_calls).most_common())
lr = [r["loc_rank"] for r in out if r["loc_rank"] is not None]
print(f"locate used first-ish in {len(lr)}/{len(out)} tasks; gold file rank: {Counter(lr)} (0 = not shown)")
print("resolved by gold-read-before-edit:", Counter((r["gold_read"], r["ok"]) for r in out))
print("first edit at call (resolved):", sorted(r["first_edit"] or 0 for r in ok),
      " (failed):", sorted(r["first_edit"] or 0 for r in out if not r["ok"]))
print(f"agent time: total {sum(r['s'] for r in out)/60:.0f} min, mean {st.mean(r['s'] for r in out):.0f}s")
