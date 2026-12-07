"""Measure how many SWE-rebench tasks could run in our offline Kaggle sandbox (no task building yet).

Builds + pushes a Kaggle CPU notebook (internet ON, same docker image as the eval/rollout notebooks) that:
  1. records the image's installed packages (pip freeze),
  2. downloads nebius/SWE-rebench (CC-BY-4.0) parquet files,
  3. counts rows passing each filter: permissive license, every frozen requirement already installed, not one of
     the four public-practice repos, 1-2 source files and 3-120 changed lines, 1-30 FAIL_TO_PASS tests,
  4. measures issue vagueness (same rule as our public-task analysis) and writes candidates.csv (ids + stats only).
Usage: python tools/synth/measure_rebench.py --slug g4-rebench-measure --push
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

CELL = r'''
import json, re, subprocess, sys, time, collections
from pathlib import Path
import pandas as pd
T0 = time.time()
OUT = Path('/kaggle/working'); OUT.mkdir(exist_ok=True)
freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
norm = lambda n: re.sub(r'[-_.]+', '-', n.strip().lower())
installed = {norm(l.split('==')[0].split(' @ ')[0]) for l in freeze.splitlines() if l and not l.startswith('#')}
(OUT / 'image_freeze.txt').write_text(freeze)
print('installed packages in image:', len(installed))

from huggingface_hub import snapshot_download
d = snapshot_download('nebius/SWE-rebench', repo_type='dataset', allow_patterns=['*.parquet'])
files = sorted(Path(d).rglob('*.parquet'))
print('parquet files:', [str(f.relative_to(d)) for f in files])
df = pd.concat([pd.read_parquet(f).assign(_split=f.parent.name + '/' + f.stem) for f in files], ignore_index=True)
df = df.drop_duplicates('instance_id')
print('rows:', len(df), '| columns:', list(df.columns))

PERMISSIVE = re.compile(r'\b(MIT|BSD|Apache|ISC|PSF|Python Software Foundation|Unlicense|Zlib|0BSD)\b', re.I)
BANNED = {'fastapi/fastapi', 'textualize/rich', 'psf/requests', 'encode/httpx'}
SKIP_REQ = {'pip', 'setuptools', 'wheel',
            # backports built into Python 3.11+ (our image runs 3.12), and pytest plugins our runs disable
            'tomli', 'exceptiongroup', 'py', 'pytest-cov', 'coverage', 'iniconfig', 'importlib-metadata',
            'importlib-resources', 'typing-extensions', 'zipp', 'backports-zoneinfo'}

def reqs(r):
    v = r.get('requirements')
    text = v if isinstance(v, str) else '\n'.join(v) if isinstance(v, (list, tuple)) else ''
    names = []
    for l in text.splitlines():
        l = l.strip()
        if not l or l.startswith(('#', '-e', '--')):
            continue
        m = re.match(r'([A-Za-z0-9_.\-]+)', l)
        if m:
            names.append(norm(m.group(1)))
    return names

def own_pkg(repo):
    return norm(repo.split('/')[-1])

def patch_stats(p):
    files = set(re.findall(r'^\+\+\+ b/(\S+)', p or '', re.M))
    src = [f for f in files if f.endswith('.py') and not re.search(r'(^|/)(tests?|testing)/|(^|/)test_|_test\.py$', f)]
    lines = sum(1 for l in (p or '').splitlines() if (l.startswith('+') or l.startswith('-')) and not l.startswith(('+++', '---')))
    return len(files), len(src), lines

def vague(ps):
    body = re.sub(r'<!--.*?-->', '', ps or '', flags=re.S); body = re.sub(r'https?://\S+', '', body)
    body = re.sub(r'(?m)^\s*-\s*\[[ xX]\].*$', '', body)
    return len(re.findall(r'[A-Za-z]{3,}', body)) < 25

rows = []
for r in df.to_dict('records'):
    repo = str(r.get('repo', '')).lower()
    names = reqs(r)
    missing = [n for n in names if n not in installed and n not in SKIP_REQ and n != own_pkg(repo)]
    nf, nsrc, nlines = patch_stats(r.get('patch'))
    try:
        f2p = json.loads(r['FAIL_TO_PASS']) if isinstance(r.get('FAIL_TO_PASS'), str) else list(r.get('FAIL_TO_PASS') or [])
    except Exception:
        f2p = []
    rows.append(dict(instance_id=r['instance_id'], repo=repo, split=r['_split'], license=str(r.get('license_name')),
                     permissive=bool(PERMISSIVE.search(str(r.get('license_name') or ''))), banned=repo in BANNED,
                     n_req=len(names), n_missing=len(missing), missing=' '.join(missing[:8]),
                     files=nf, src_files=nsrc, lines=nlines, f2p=len(f2p),
                     issue_chars=len(r.get('problem_statement') or ''), vague=vague(r.get('problem_statement'))))
m = pd.DataFrame(rows)
steps = [('all rows', m.index == m.index),
         ('permissive license', m.permissive),
         ('not a public-practice repo', ~m.banned),
         ('all requirements installed', m.n_missing == 0),
         ('1-2 source files, 3-120 lines', m.src_files.between(1, 2) & m.lines.between(3, 120)),
         ('1-30 FAIL_TO_PASS', m.f2p.between(1, 30))]
mask = m.index == m.index
for name, cond in steps:
    mask = mask & cond
    print(f'{name:32s} {int(mask.sum()):6d}  ({m[mask].repo.nunique()} repos)')
keep = m[mask].copy()
print('kept vague-title issues:', int(keep.vague.sum()), '| median issue chars', int(keep.issue_chars.median()) if len(keep) else 0)
print('top repos:', keep.repo.value_counts().head(25).to_dict())
near = m[m.permissive & ~m.banned & (m.n_missing.between(1, 2)) & m.src_files.between(1, 2) & m.lines.between(3, 120) & m.f2p.between(1, 30)]
print('one or two missing packages away:', len(near), '| most-missing:', collections.Counter(' '.join(near.missing).split()).most_common(20))
keep.to_csv(OUT / 'candidates.csv', index=False)
m.drop(columns=['missing']).to_csv(OUT / 'all_rows_stats.csv', index=False)
print(f'done in {time.time() - T0:.0f}s')
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [{"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": CELL.strip()}]}
    out = HERE.parent.parent / "research" / "nb_out" / f"{a.slug}.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)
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
    r = subprocess.run(["C:/dev/kaggle-cli/Scripts/kaggle.exe", "kernels", "push", "-p", str(tmp), "-t", "7200"],
                       env=env, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
