"""Wait until every listed TPU notebook has EXPORTED an adapter, then run a command. Run detached; read the log.

"COMPLETE" alone is not enough: a Quick Save (a version saved without running) also reads COMPLETE, with no outputs.
So each notebook must be COMPLETE and list adapter_model.safetensors among its output files. Python, not bash:
long Git-bash loops on Windows die with cygwin fork errors ("couldn't create signal pipe").
Usage: python tools/when_adapters.py g4-tpu-a1,g4-tpu-a2 72 -- <command ...>
"""
import datetime as dt
import os
import re
import subprocess
import sys
import time

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc):%m-%d %H:%M} {msg}", flush=True)


def cli(*args):
    try:
        return subprocess.run([CLI, *args], env=ENV, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=180).stdout or ""
    except Exception:
        return ""


def status(slug):
    m = re.search(r'KernelWorkerStatus\.(\w+)', cli("kernels", "status", f"munalsingh/{slug}"))
    return m.group(1) if m else None                       # None = unreadable: keep waiting, never act on it


def has_adapter(slug):
    return "adapter_model.safetensors" in cli("kernels", "files", f"munalsingh/{slug}", "--page-size", "200")


def main() -> int:
    slugs, hours = sys.argv[1].split(","), float(sys.argv[2])
    cmd = sys.argv[sys.argv.index("--") + 1:]
    t0, last, done = time.time(), {}, set()
    while len(done) < len(slugs):
        if time.time() - t0 > hours * 3600:
            log(f"gave up after {hours} h; done: {sorted(done)}")
            return 1
        for s in slugs:
            if s in done:
                continue
            st = status(s)
            if st != last.get(s):
                log(f"{s}: {st}")
                last[s] = st
            if st == "COMPLETE" and has_adapter(s):
                log(f"{s}: adapter exported")
                done.add(s)
        if len(done) < len(slugs):
            time.sleep(300)
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("command output: " + ((r.stdout or "") + (r.stderr or "")).strip()[-800:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
