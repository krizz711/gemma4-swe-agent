"""Wait until a Kaggle notebook finishes, then run a command (only if it COMPLETEd). Run detached; read the log.

Usage: python tools/when_complete.py <slug> <max_hours> -- <command ...>
e.g.   python tools/when_complete.py g4-tpu-r2 24 -- python tools/build_eval_notebook.py ... --push --park
"""
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8",
           **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc):%m-%d %H:%M} {msg}", flush=True)


def status(slug):
    try:
        out = subprocess.run([CLI, "kernels", "status", f"munalsingh/{slug}"], env=ENV, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=120).stdout
    except Exception:
        return None
    m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out or "")
    return m.group(1).upper() if m else None


def main() -> int:
    slug, hours = sys.argv[1], float(sys.argv[2])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    t0 = time.time()
    st = None
    while time.time() - t0 < hours * 3600:
        st = status(slug)                     # None = unreadable (network down): keep waiting, never act on it
        if st in ("COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"):
            break
        time.sleep(300)
    log(f"{slug}: {st}")
    if st != "COMPLETE":
        log("not running the command")
        return 1
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("command output: " + ((r.stdout or "") + (r.stderr or "")).strip()[-600:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
