"""Check render_sft --strip-hints on real pilot rollout calls.

Task A: a hint appended to its issue -> rendered example kept, hint text absent from the decoded tokens.
Task B: same, but the model's reasoning mentions the hint -> its segments are dropped.
Usage: C:/dev/gemma4-venv/Scripts/python tools/train/test_strip_hints.py
"""
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "research" / "pilot_rollout"
HINT = "\n\nPractice hint: the change belongs in pkg/zzz_hint_marker.py. The finished change must provide qqq_marker."

rows = [json.loads(l) for l in (PILOT / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
solved = [r["id"] for r in rows if r["resolved"]]
task_a, task_b = solved[0], solved[1]


def add_hint(msgs):
    out = []
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), str) and "Practice hint" not in m["content"] \
                and not m["content"].startswith("For context"):
            m = {**m, "content": m["content"] + HINT}
        out.append(m)
    return out


td = Path(tempfile.mkdtemp())
calls_out = td / "calls.jsonl.gz"
with gzip.open(PILOT / "calls.jsonl.gz", "rt", encoding="utf-8") as fin, gzip.open(calls_out, "wt", encoding="utf-8") as fout:
    for line in fin:
        rec = json.loads(line)
        if rec.get("task") in (task_a, task_b):
            rec["messages"] = add_hint(rec["messages"])
            if rec["task"] == task_b and isinstance(rec.get("response"), dict):
                rec["response"]["reasoning_content"] = (rec["response"].get("reasoning_content") or "") + " The hint says so."
        fout.write(json.dumps(rec) + "\n")
issues = td / "issues.jsonl"
issues.write_text("".join(json.dumps(dict(instance_id=t, hint=HINT)) + "\n" for t in (task_a, task_b)), encoding="utf-8")
out = td / "sft.jsonl"
r = subprocess.run([sys.executable, str(ROOT / "tools/train/render_sft.py"), "--calls", str(calls_out), "--rows",
                    str(PILOT / "rows.jsonl"), "--out", str(out), "--only-resolved", "--strip-hints", str(issues)],
                   capture_output=True, text=True)
print(r.stdout.strip() or r.stderr[-800:])
sys.path.insert(0, str(ROOT / "tools/train"))
from render_sft import load_tokenizer  # noqa: E402
tok, _ = load_tokenizer()
ex = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
a = [e for e in ex if e["task"] == task_a]
b = [e for e in ex if e["task"] == task_b]
leak = any("zzz_hint_marker" in tok.decode(e["input_ids"]) or "Practice hint" in tok.decode(e["input_ids"]) for e in ex)
print(f"task A ({task_a}): {len(a)} examples, segments {[e['segment'] for e in a]}")
print(f"task B ({task_b}): {len(b)} examples (expect 0)")
print("hint text in any rendered example:", leak)
ok = len(a) >= 1 and all(e["segment"] == 0 for e in a) and len(b) == 0 and not leak
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
