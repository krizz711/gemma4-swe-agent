"""Publish rendered SFT jsonl files as a private Kaggle dataset (create, or add a new version if it exists).

Usage: python tools/train/publish_sft.py <slug> <file.jsonl> [<file.jsonl> ...] [--note "version note"]
The TPU notebook attaches it with --data munalsingh/<slug> --data-file <name>.jsonl.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# the CLI's reply carries progress-bar glyphs; under python -I a cp1252 console crashed printing it after a good upload
sys.stdout.reconfigure(errors="replace")

CLI = "C:/dev/kaggle-cli/Scripts/kaggle.exe"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--note", default="update")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json
    d = Path(tempfile.mkdtemp(prefix="sftpub_"))
    for f in a.files:
        shutil.copy(f, d / Path(f).name)
        n = sum(1 for _ in open(f, encoding="utf-8"))
        print(f"{Path(f).name}: {n} examples, {Path(f).stat().st_size // 2**20} MB")
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": a.slug, "id": f"munalsingh/{a.slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    exists = subprocess.run([CLI, "datasets", "status", f"munalsingh/{a.slug}"], env=env, capture_output=True, encoding="utf-8", errors="replace",
                            text=True).returncode == 0
    cmd = ([CLI, "datasets", "version", "-p", str(d), "-m", a.note] if exists
           else [CLI, "datasets", "create", "-p", str(d)])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(("version" if exists else "create"), "->", ((r.stdout or "") + (r.stderr or "")).strip()[-400:])
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
