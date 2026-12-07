"""Run a command at a UTC time, after checking our weekly GPU quota has reset. Run detached; read the log.

Usage: python tools/run_at.py <YYYY-MM-DDTHH:MM> <min_free_gpu_hours> -- <command ...>
e.g.   python tools/run_at.py 2026-10-17T00:10 4 -- python tools/teacher/build_runtime_gate.py ... --push
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kmcp  # noqa: E402


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc):%m-%d %H:%M} {msg}", flush=True)


def free_gpu_hours():
    try:
        kmcp.init()
        q = kmcp.call("get_accelerator_quota", {})["gpu_quota"]
        return (float(q["total_time_allowed"].rstrip("s")) - float(q["time_used"].rstrip("s"))) / 3600
    except Exception as e:
        log(f"quota check failed: {e}")
        return None


def main() -> int:
    when = dt.datetime.fromisoformat(sys.argv[1]).replace(tzinfo=dt.timezone.utc)
    need = float(sys.argv[2])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    log(f"waiting until {when:%Y-%m-%d %H:%M} UTC, then need {need} free GPU hours")
    while dt.datetime.now(dt.timezone.utc) < when:
        time.sleep(60)
    for _ in range(36):                     # up to 3 h of retries if the quota or network is not ready
        free = free_gpu_hours()
        log(f"free GPU hours: {free}")
        if free is not None and free >= need:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            log("command output: " + ((r.stdout or "") + (r.stderr or "")).strip()[-800:])
            return r.returncode
        time.sleep(300)
    log("quota never reached the threshold; not running")
    return 1


if __name__ == "__main__":
    sys.exit(main())
