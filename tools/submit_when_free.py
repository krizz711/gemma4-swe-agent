"""Wait until no submission is pending, then submit a zip, but only before a UTC deadline (the user's approved day).

Kaggle allows one pending submission per team. Usage:
  python tools/submit_when_free.py <zip> "<message>" <deadline ISO UTC, e.g. 2026-10-09T23:50>
"""
import datetime as dt
import os
import shutil
import subprocess
import sys
import tempfile
import time

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"
COMP = "gemma-4-developer-agent"
zip_path, message, deadline = sys.argv[1], sys.argv[2], dt.datetime.fromisoformat(sys.argv[3]).replace(tzinfo=dt.timezone.utc)
env = dict(os.environ, PYTHONIOENCODING="utf-8",
           **({"KAGGLE_API_TOKEN": open(os.path.expanduser("~/.kaggle/access_token")).read().strip()}
              if os.path.exists(os.path.expanduser("~/.kaggle/access_token")) else {}))   # else kaggle.json


def submissions():
    return subprocess.run([CLI, "competitions", "submissions", "-c", COMP], env=env, capture_output=True,
                          text=True, timeout=120).stdout


while True:
    now = dt.datetime.now(dt.timezone.utc)
    try:
        out = submissions()
    except Exception as e:  # transient CLI/network errors: keep waiting
        out = f"error {e}"
    # Only a readable listing (with status rows) can say "nothing pending". An empty or failed listing (the network
    # was down on 11 Oct and the old check read that as "free") means: wait and look again.
    readable = "SubmissionStatus." in out
    if readable and "PENDING" not in out:
        print(f"{now:%H:%M} UTC: no pending submission. Latest rows:")
        print("\n".join(out.splitlines()[2:5]), flush=True)
        if now >= deadline:
            print(f"Past the approved deadline {deadline:%Y-%m-%d %H:%M} UTC: NOT submitting.")
            break
        d = tempfile.mkdtemp()
        shutil.copy(zip_path, os.path.join(d, "submission.zip"))
        try:
            r = subprocess.run([CLI, "competitions", "submit", "-c", COMP, "-f", "submission.zip", "-m", message],
                               cwd=d, env=env, capture_output=True, text=True, timeout=300)
            res = (r.stdout + r.stderr).strip()
        except Exception as e:
            res = f"error {e}"
        print("submit:", res[-400:], flush=True)
        if "Successfully submitted" in res:
            print("\n".join(submissions().splitlines()[2:4]))
            break
        print("submit did not go through; retrying in 10 minutes", flush=True)
        time.sleep(600)
        continue
    if now >= deadline:
        print(f"{now:%H:%M} UTC: still pending at the approved deadline: NOT submitting.")
        break
    time.sleep(300)
