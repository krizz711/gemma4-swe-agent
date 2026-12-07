"""Round-1 RFT chain: rollout notebook -> SFT data -> Kaggle dataset -> TPU LoRA training, unattended.

Each step checks its output and the chain stops (it never pushes training) on a failed check.
Run detached; read the log. Usage:
  python tools/train/r1_chain.py <rollout slug> <dataset slug> <tpu slug>
  e.g. python tools/train/r1_chain.py g4-rollout-cf-r1 g4-sft-r1 g4-tpu-r1
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import kmcp  # noqa: E402

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"
HARNESS_PY = "C:/dev/gemma4-venv/Scripts/python.exe"   # has transformers for the chat-template render
ENV = dict(os.environ, PYTHONIOENCODING="utf-8",
           **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json
MIN_ROWS, MIN_RESOLVED, MIN_EXAMPLES = 120, 60, 80


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc):%m-%d %H:%M} {msg}", flush=True)


def cli(*args, timeout=300):
    r = subprocess.run([CLI, *args], env=ENV, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def kernel_status(slug):
    m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', cli("kernels", "status", f"munalsingh/{slug}"))
    return m.group(1).upper() if m else None


def main() -> int:
    rollout, dataset, tpu = sys.argv[1:4]
    out = ROOT / "research" / rollout
    out.mkdir(parents=True, exist_ok=True)
    # 1. wait for the rollout notebook (up to 12 h)
    t0 = time.time()
    while time.time() - t0 < 12 * 3600:
        try:
            st = kernel_status(rollout)
        except Exception as e:   # transient CLI errors
            st = f"error {e}"
        if st in ("COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"):
            break
        time.sleep(300)
    log(f"rollout {rollout}: {st}")
    if st != "COMPLETE":
        log("STOP: rollout did not complete")
        return 1
    # 2. download rows / calls / issues
    kmcp.init()
    files, token = [], None
    while True:   # the listing pages at 500 files; a 280-task rollout has ~1,100
        req = {"userName": "munalsingh", "kernelSlug": rollout, **({"pageToken": token} if token else {})}
        page = kmcp.call("list_notebook_session_output", req)
        files += page.get("files", [])
        token = page.get("next_page_token")
        if not token:
            break
    want = {"rows.jsonl", "calls.jsonl.gz", "issues.jsonl"}
    for f in files:
        if f.get("file_name") in want:
            urllib.request.urlretrieve(f["url"], out / f["file_name"])
    missing = [w for w in want if not (out / w).exists()]
    if missing:
        log(f"STOP: missing outputs {missing}")
        return 1
    rows = [json.loads(l) for l in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n_res = sum(bool(r.get("resolved")) for r in rows)
    log(f"rows {len(rows)}, resolved {n_res}, crashes {sum(1 for r in rows if r.get('crash'))}")
    if len(rows) < MIN_ROWS or n_res < MIN_RESOLVED:
        log("STOP: too few rows or resolved runs")
        return 1
    # 3. render resolved runs into SFT segments
    sft = ROOT / "research" / "sft" / f"{dataset.replace('g4-sft-', '')}.jsonl"
    # Hint-then-hide rollouts record each task's practice hint in issues.jsonl: render_sft removes it from training text.
    n_hints = sum(1 for l in (out / "issues.jsonl").read_text(encoding="utf-8").splitlines()
                  if l.strip() and json.loads(l).get("hint"))
    strip = ["--strip-hints", str(out / "issues.jsonl")] if n_hints else []
    log(f"hinted tasks in this rollout: {n_hints}")
    r = subprocess.run([HARNESS_PY, str(ROOT / "tools/train/render_sft.py"), "--calls", str(out / "calls.jsonl.gz"),
                        "--rows", str(out / "rows.jsonl"), "--out", str(sft), "--only-resolved", "--max-tokens", "16384",
                        *strip],
                       capture_output=True, text=True, env=ENV)
    log("render: " + (r.stdout + r.stderr).strip()[-400:])
    n_ex = sum(1 for _ in sft.open(encoding="utf-8")) if sft.exists() else 0
    if r.returncode != 0 or n_ex < MIN_EXAMPLES or "misaligned" not in r.stdout:
        log(f"STOP: render failed or only {n_ex} examples")
        return 1
    # 4. publish as a private dataset and wait until Kaggle marks it ready
    r = subprocess.run([sys.executable, str(ROOT / "tools/train/publish_sft.py"), dataset, str(sft),
                        "--note", f"{rollout}: {n_ex} segments from {n_res} resolved runs"],
                       capture_output=True, text=True, env=ENV)
    log("publish: " + (r.stdout + r.stderr).strip()[-300:])
    for _ in range(60):
        if cli("datasets", "status", f"munalsingh/{dataset}").strip().endswith("ready"):
            break
        time.sleep(60)
    else:
        log("STOP: dataset never became ready")
        return 1
    # 5. push TPU training: rank 32, lr 1e-4, 2 epochs with an epoch-1 checkpoint
    r = subprocess.run([sys.executable, str(ROOT / "tools/train/build_tpu_notebook.py"), "--slug", tpu,
                        "--data", f"munalsingh/{dataset}", "--data-file", sft.name, "--rank", "32", "--alpha", "64",
                        "--lr", "1e-4", "--epochs", "2", "--no-probe", "--buckets", "8192,16384", "--hours", "8",
                        "--push"], capture_output=True, text=True, env=ENV)
    log("tpu push: " + (r.stdout + r.stderr).strip()[-400:])
    return 0 if "successfully pushed" in r.stdout else 1


if __name__ == "__main__":
    sys.exit(main())
