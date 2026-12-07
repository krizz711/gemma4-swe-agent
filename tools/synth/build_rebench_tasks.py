"""Convert runnable SWE-rebench rows (CC-BY-4.0, real GitHub issues + PR patches) into our synthetic-task format.

Builds + pushes a Kaggle CPU notebook (internet ON, same docker image as the eval/rollout notebooks):
  cell 1 = the measure_rebench filter (permissive license, all requirements installed or built into Python 3.12,
           not a public-practice repo, 1-2 source files / 3-120 lines, 1-30 FAIL_TO_PASS);
  cell 2 = per repo (capped), clone with --filter=blob:none, extract the tree at base_commit, package it as a fresh
           one-commit snapshot (gen_tasks.make_snapshot), and write tasks.jsonl rows with the HUMAN issue text.
Output /kaggle/working/synth/ (tasks.jsonl + snapshots/), usable as --synth-sources for the audit/rollout notebooks.
Usage: python tools/synth/build_rebench_tasks.py --slug g4-synth-rebench --per-repo 8 --max-tasks 450 --push
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure_rebench import CELL as FILTER_CELL, DOCKER  # noqa: E402

CONVERT = r'''
import io, json, re, shutil, subprocess, tarfile, tempfile, time
from pathlib import Path
SRC = Path('/kaggle/working/gen_tasks.py'); SRC.write_text(GEN_SOURCE)
import sys; sys.path.insert(0, '/kaggle/working')
from gen_tasks import make_snapshot
WORK = Path('/kaggle/working/synth'); (WORK / 'snapshots').mkdir(parents=True, exist_ok=True)
EXAM_REPOS = {'pycqa/isort', 'pyparsing/pyparsing', 'carpedm20/emoji'}   # held-out exam stays unseen
full = df.set_index('instance_id')
cand = keep[~keep.repo.isin(EXAM_REPOS)].copy()
cand['_vague'] = cand.vague.astype(int)
cand = cand.sort_values(['repo', '_vague'], ascending=[True, False]).groupby('repo').head(PER_REPO)
cand = cand.sample(frac=1.0, random_state=0).head(MAX_TASKS)
print('to convert:', len(cand), 'tasks from', cand.repo.nunique(), 'repos; vague', int(cand.vague.sum()))
T1 = time.time(); clones = {}; n_ok = 0; fails = collections.Counter()
out = (WORK / 'tasks.jsonl').open('a', encoding='utf-8')
for r in cand.itertuples():
    if time.time() - T1 > WALL_S:
        print('wall budget reached'); break
    row = full.loc[r.instance_id]; repo = row['repo']
    d = clones.get(repo)
    if d is None:
        d = Path('/kaggle/tmp/rb') / repo.replace('/', '__')
        p = subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', f'https://github.com/{repo}.git', str(d)],
                           capture_output=True, text=True, timeout=900)
        if p.returncode:
            fails['clone'] += 1; clones[repo] = False; continue
        clones[repo] = d
    if d is False:
        fails['clone'] += 1; continue
    try:
        data = subprocess.run(['git', 'archive', '--format=tar', row['base_commit']], cwd=d, capture_output=True, timeout=900).stdout
        if not data:
            fails['commit missing'] += 1; continue
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td) / 'tree'; tree.mkdir()
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                tar.extractall(tree, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))
            iid = 'reb_' + re.sub(r'[^A-Za-z0-9_]+', '_', r.instance_id)
            sha = make_snapshot(tree, {}, WORK / 'snapshots' / f'{iid}.tgz')
    except Exception as e:
        fails[type(e).__name__] += 1; continue
    f2p = row['FAIL_TO_PASS']
    f2p = f2p if isinstance(f2p, str) else json.dumps(list(f2p))
    out.write(json.dumps(dict(
        instance_id=iid, repo=f'rebench/{repo}', base_commit=sha, patch=row['patch'], test_patch=row['test_patch'],
        problem_statement=row['problem_statement'], hints_text='', created_at=str(row['created_at']), FAIL_TO_PASS=f2p,
        meta=dict(kind='rebench', source='nebius/SWE-rebench (CC-BY-4.0)', original_id=r.instance_id,
                  license=str(row.get('license_name')), vague=bool(r.vague), lines_changed=int(r.lines)))) + '\n')
    out.flush(); n_ok += 1
    if n_ok % 25 == 0:
        print(f'{n_ok} converted [{time.time()-T1:.0f}s]', flush=True)
out.close()
print(f'converted {n_ok}; failures {dict(fails)}; {time.time()-T1:.0f}s')
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--per-repo", type=int, default=8)
    ap.add_argument("--max-tasks", type=int, default=450)
    ap.add_argument("--wall-hours", type=float, default=4.0)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    cfg = (f"PER_REPO = {a.per_repo}\nMAX_TASKS = {a.max_tasks}\nWALL_S = {int(a.wall_hours * 3600)}\n"
           f"GEN_SOURCE = {(HERE / 'gen_tasks.py').read_text(encoding='utf-8')!r}\n")
    cells = [cfg, FILTER_CELL.strip(), CONVERT.strip()]
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": c} for c in cells]}
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)
    if not a.push:
        return 0
    lint = subprocess.run(["C:/dev/kh-venv/Scripts/python.exe", "-I", str(HERE.parent / "lint_notebook.py"), str(out)],
                          capture_output=True, text=True)
    print(lint.stdout.strip())
    if lint.returncode:
        print("NOT PUSHED: notebook lint failed")
        return 1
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
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp),
                        "-t", str(int(a.wall_hours * 3600 + 1800))], env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
