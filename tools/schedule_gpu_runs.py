"""Push queued GPU notebooks after the weekly quota reset, one after another.

Each job is a build_eval_notebook.py argument list. A push refused because another GPU session is active is
retried every 10 minutes. Prints one line per attempt (run detached; read the log).
Usage: python tools/schedule_gpu_runs.py <start ISO UTC> <jobs.json>
"""
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
start = dt.datetime.fromisoformat(sys.argv[1]).replace(tzinfo=dt.timezone.utc)
jobs = json.loads(Path(sys.argv[2]).read_text())
now = lambda: dt.datetime.now(dt.timezone.utc)
print(f"{now():%H:%M} waiting until {start:%Y-%m-%d %H:%M} UTC for {len(jobs)} jobs", flush=True)
while now() < start:
    time.sleep(60)
for job in jobs:
    for attempt in range(150):
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_eval_notebook.py"), *job, "--push"],
                           cwd=ROOT, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().replace("\n", " | ")
        print(f"{now():%m-%d %H:%M} {job[job.index('--slug') + 1]} attempt {attempt}: {out[-300:]}", flush=True)
        if "successfully pushed" in out:
            break
        time.sleep(600)
print(f"{now():%H:%M} done", flush=True)
