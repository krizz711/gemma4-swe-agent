"""Park the two 3-arm adapter evals (v11 / v11+A1 / v11+A2) for teammates: g4-ad-pub (73 public) and g4-ad-exam (25).

Adapter dirs are qualified by the TPU notebook slug (both export a dir named `adapter`).
Usage: python tools/park_adapter_evals.py   (normally run by tools/when_adapters.py once both adapters exist)
"""
import subprocess
import sys

PY = [sys.executable, "-X", "utf8", "tools/build_eval_notebook.py"]
V = "submissions/v11-prompt"
COMMON = ["--arms", f"v11={V},a1={V}+g4-tpu-a1/adapter,a2={V}+g4-tpu-a2/adapter",
          "--adapter-sources", "munalsingh/g4-tpu-a1,munalsingh/g4-tpu-a2",
          "--mode", "real", "--par", "3", "--fast-kv", "--push", "--park"]
RUNS = [["--tasks", "research/splits/gradable.txt", "--slug", "g4-ad-pub", "--wall-hours", "10"],
        ["--synth-sources", "munalsingh/g4-synth-pr", "--commit-issues", "--tasks",
         "research/splits/pr_exam_heldout.txt", "--slug", "g4-ad-exam", "--wall-hours", "4"]]

rc = 0
for extra in RUNS:
    r = subprocess.run(PY + COMMON + extra, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("\n".join(((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-2:]))
    rc |= r.returncode
sys.exit(rc)
