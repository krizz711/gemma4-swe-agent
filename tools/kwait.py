"""Wait until a Kaggle notebook session leaves QUEUED/RUNNING, then print its status and log tail.

Usage: python tools/kwait.py <slug> [max_minutes] [early_exit_seconds]
"""
import json
import os
import re
import subprocess
import sys
import time

import kmcp

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # logs contain non-cp1252 text on Windows consoles

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"


def cli_status(slug):
    """Status word from the Kaggle CLI (the MCP status call returned {} for some sessions)."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               **({"KAGGLE_API_TOKEN": open(os.path.expanduser("~/.kaggle/access_token")).read().strip()}
              if os.path.exists(os.path.expanduser("~/.kaggle/access_token")) else {}))   # else kaggle.json
    out = subprocess.run([CLI, "kernels", "status", f"munalsingh/{slug}"], env=env, capture_output=True,
                         text=True, timeout=120).stdout
    m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out)
    return m.group(1).upper() if m else None

slug = sys.argv[1]
max_min = float(sys.argv[2]) if len(sys.argv) > 2 else 600
kmcp.init()
t0 = time.time()
status = None
while time.time() - t0 < max_min * 60:
    try:
        status = cli_status(slug) or kmcp.call("get_notebook_session_status",
                                               {"userName": "munalsingh", "kernelSlug": slug}).get("status")
    except Exception as e:  # transient API errors: re-init and keep waiting
        status = f"poll error {e}"
        try:
            kmcp.init()
        except Exception:
            pass
    if status is not None and status not in ("QUEUED", "RUNNING", "NEW_SCRIPT") and not str(status).startswith("poll error"):
        break
    time.sleep(30)
print(f"status={status} after {(time.time() - t0) / 60:.1f} min", flush=True)
try:
    r = kmcp.call("list_notebook_session_output", {"userName": "munalsingh", "kernelSlug": slug})
    log = json.loads(r["log"]) if r.get("log") else []
    noise = ("ebug", "frozen", "PYDEVD", "to python to disable")
    txt = "".join(e["data"] for e in log if not any(n in e["data"] for n in noise))
    print(txt[-6000:])
    print("files:", [f.get("fileName") or f.get("name") for f in r.get("files", [])][:40])
except Exception as e:
    print("log fetch failed:", e)
