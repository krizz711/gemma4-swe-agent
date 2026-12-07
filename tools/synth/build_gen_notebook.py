"""Build + push a Kaggle CPU notebook that runs gen_tasks.py over a list of repositories.

Internet is ON (it clones repos); no GPU, no competition data needed. Output: /kaggle/working/synth/
(tasks.jsonl + snapshots/*.tgz + gen_log.txt). Usage:
  python tools/synth/build_gen_notebook.py --slug g4-synth-a --repos 0:9 --max-tasks 30 --push
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

# name, git url, package prefix to mutate, tests path. Flat layouts only (src/ layouts fail in the
# subprocess sandbox), and test suites that need only what the Kaggle image has (research/env_probe).
REPOS = [
    ("pyparsing", "https://github.com/pyparsing/pyparsing.git", "pyparsing", "tests"),
    ("inflect", "https://github.com/jaraco/inflect.git", "inflect", "tests"),
    ("funcy", "https://github.com/Suor/funcy.git", "funcy", "tests"),
    ("jmespath", "https://github.com/jmespath/jmespath.py.git", "jmespath", "tests"),
    ("boltons", "https://github.com/mahmoud/boltons.git", "boltons", "tests"),
    ("tomlkit", "https://github.com/python-poetry/tomlkit.git", "tomlkit", "tests"),
    ("markdown", "https://github.com/Python-Markdown/markdown.git", "markdown", "tests"),
    ("pygments", "https://github.com/pygments/pygments.git", "pygments", "tests"),
    ("isort", "https://github.com/PyCQA/isort.git", "isort", "tests"),
    ("pathspec", "https://github.com/cpburnz/python-pathspec.git", "pathspec", "tests"),
    ("emoji", "https://github.com/carpedm20/emoji.git", "emoji", "tests"),
    ("bleach", "https://github.com/mozilla/bleach.git", "bleach", "tests"),
    ("simplejson", "https://github.com/simplejson/simplejson.git", "simplejson", "simplejson/tests"),
    ("html5lib", "https://github.com/html5lib/html5lib-python.git", "html5lib", "html5lib/tests"),
    ("pycodestyle", "https://github.com/PyCQA/pycodestyle.git", "pycodestyle.py", "testing"),
    ("networkx", "https://github.com/networkx/networkx.git", "networkx/algorithms", "networkx/algorithms"),
]

RUN = r'''
import json, os, subprocess, sys, time
from pathlib import Path
T0 = time.time()
WORK = Path('/kaggle/working/synth'); WORK.mkdir(parents=True, exist_ok=True)
SRC = Path('/kaggle/working/gen_tasks.py'); SRC.write_text(GEN_SOURCE)
PR_SRC = Path('/kaggle/working/gen_pr_mirror.py'); PR_SRC.write_text(PR_SOURCE)
log = open(WORK / 'gen_log.txt', 'a')
for name, url, pkg, tests in REPOS:
    if time.time() - T0 > WALL_S:
        print('wall budget reached'); break
    d = Path('/kaggle/tmp') / name
    if not d.exists():
        depth = [] if MODE == 'pr' else ['--depth', '1']   # PR mirror needs the history
        r = subprocess.run(['git', 'clone', '-q', *depth, url, str(d)], capture_output=True, text=True)
        if r.returncode:
            print(name, 'clone failed', r.stderr[-300:]); continue
    t = time.time()
    try:
        if MODE == 'pr':
            cmd = [sys.executable, str(PR_SRC), '--repo', str(d), '--name', name, '--package', pkg,
                   '--tests', tests, '--out', str(WORK), '--max-tasks', str(MAX_TASKS)]
        else:
            cmd = [sys.executable, str(SRC), '--repo', str(d), '--name', name, '--package', pkg,
                   '--tests', tests, '--out', str(WORK), '--max-tasks', str(MAX_TASKS), '--max-tries', str(MAX_TRIES)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=PER_REPO_S)
        out = (r.stdout + r.stderr)
    except subprocess.TimeoutExpired as e:  # a slow suite must not kill the whole notebook (g4-synth-a, pyparsing)
        out = ((e.stdout or b'').decode(errors='ignore') if isinstance(e.stdout, bytes) else (e.stdout or '')) + ' TIMEOUT'

    log.write(f'===== {name}\n{out}\n'); log.flush()
    print(f'{name}: {time.time()-t:.0f}s', out.strip().splitlines()[-1] if out.strip() else '(no output)', flush=True)
log.close()
n = sum(1 for _ in open(WORK / 'tasks.jsonl')) if (WORK / 'tasks.jsonl').exists() else 0
print(f'TOTAL tasks: {n} in {time.time()-T0:.0f}s')
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--repos", default="0:999", help="slice of REPOS, e.g. 0:9")
    ap.add_argument("--max-tasks", type=int, default=30)
    ap.add_argument("--max-tries", type=int, default=250)
    ap.add_argument("--wall-hours", type=float, default=8.0)
    ap.add_argument("--mode", choices=["mutate", "pr"], default="mutate", help="pr = PR-mirror tasks from history")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.repos.split(":"))
    repos = REPOS[lo:hi]
    cfg = (f"REPOS = {json.dumps(repos)}\nMAX_TASKS = {a.max_tasks}\nMAX_TRIES = {a.max_tries}\n"
           f"WALL_S = {int(a.wall_hours * 3600)}\nPER_REPO_S = {int(a.wall_hours * 3600 / max(len(repos), 1)) + 600}\n"
           f"GEN_SOURCE = {(HERE / 'gen_tasks.py').read_text(encoding='utf-8')!r}\n"
           f"PR_SOURCE = {(HERE / 'gen_pr_mirror.py').read_text(encoding='utf-8')!r}\nMODE = {a.mode!r}\n")
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
                    for s in (cfg, RUN.strip())]}
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(repos)} repos {[r[0] for r in repos]}")
    if not a.push:
        return 0
    meta = {"id": f"munalsingh/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "docker_image": DOCKER, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    tmp = Path(tempfile.mkdtemp(prefix="kpush_"))
    shutil.copy(out, tmp / f"{a.slug}.ipynb")
    (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               **({"KAGGLE_API_TOKEN": Path(os.path.expanduser("~/.kaggle/access_token")).read_text().strip()}
                  if Path(os.path.expanduser("~/.kaggle/access_token")).exists() else {}))   # else kaggle.json
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp), "-t", str(int(a.wall_hours * 3600 + 1800))],
                       env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
