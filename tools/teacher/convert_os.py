"""1:1 conversion of Open-SWE-Traces OpenHands trajectories (nvidia/Open-SWE-Traces, CC-BY-4.0; generator
DeepSeek-V4-Flash-0731, MIT) to OUR tools, keeping the teacher's OWN reasoning on every step.

Unlike convert.py (which compresses a ~50-call Qwen3-Coder run into ~10 steps and has no teacher reasoning), this keeps
every teacher step in order, so each step's reasoning is the one the teacher wrote before that very action:
  execute_bash            -> run_command (leading `cd /workspace/<dir> &&` dropped, /workspace/<dir> -> /workspace in
                             command, output and reasoning); output = the teacher's real output without OpenHands
                             markers, cut at the harness's 5000 chars, as our run_ok / run_error JSON
  str_replace_editor view -> run_command `nl -ba F | sed -n 'A,Bp'` (or `nl -ba F`); output from the replayed file
  str_replace/insert/create -> ONE edit-lines call (line numbers from the replayed file); output = OUR edit_lines.py
  think                   -> its text joins the next step's reasoning; finish -> submit_patch
A step with no written reasoning is kept as 'teacher_silent' (in the history, zero loss): Gemma is never trained to
act without thinking. Steps with reasoning are 'teacher'.
Rejected (counted, never repaired): unknown task metadata, > MAX_CALLS calls, parallel calls, an editor edit of a test
file or of a file outside the final patch, a failed teacher editor call, undo_edit, timeouts, no finish, a workspace dir
that is not the run's own (a teacher typo that would not exist for us), commands on the image's installed copy at
/<repo> (an environment quirk the scorer lacks), and any run
whose replayed edits do not reproduce the teacher's model_patch exactly (this also catches shell commands that changed
a patch file, which we do not replay).
Usage: python tools/teacher/convert_os.py --shards C:/dev/gemma4-data/opentraces/ds/*.parquet
       --meta C:/dev/gemma4-data/opentraces/meta --out research/teacher/converted_os_ds.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
from census import excluded  # noqa: E402
from scorer_format import nl_ba, run_error, run_ok, skill_result, submit_result, workspace_tree  # noqa: E402

MAX_CALLS = 28
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
EDITOR_FAILED = ("No replacement was performed", "did not appear verbatim", "Invalid `", "ERROR:", "is not a valid")
FOREIGN_WDIR = re.compile(r"/workspace/[\w.-]+__[\w.-]+__\d")      # left after rewrite() = not the real workspace dir
LEAKED_MARKUP = re.compile(r"DSML|</?think>|<tool_call>|<function=")
IN_REPO_VENV = re.compile(r"(?<![\w-])\.?venv/bin/|\.activate\.sh|source\s+\.?venv\b")
SOURCE = "nvidia/Open-SWE-Traces openhands/deepseek_v4_flash_0731"


def load_meta(meta_dir: Path) -> dict:
    """instance_id -> (repo, base commit, problem statement), from SWE-rebench-V2 and Scale-SWE."""
    out = {}
    for f in meta_dir.glob("rebench_v2*.parquet"):
        for r in pq.read_table(f, columns=["instance_id", "repo", "base_commit", "problem_statement"]).to_pylist():
            out[r["instance_id"]] = (r["repo"], r["base_commit"], r["problem_statement"])
    for f in meta_dir.glob("scale_swe*.parquet"):          # Scale-SWE: `repo` is the bare name, the owner is `user`
        cols = ["instance_id", "user", "repo", "parent_commit", "problem_statement"]
        for r in pq.read_table(f, columns=cols).to_pylist():
            out.setdefault(r["instance_id"], (f"{r['user']}/{r['repo']}", r["parent_commit"], r["problem_statement"]))
    return out


def patch_files(patch: str) -> set:
    return set(re.findall(r"^\+\+\+ b/(\S+)", patch or "", re.M))


def repo_dir(msgs) -> str:
    """The run's workspace dir: SWE-rebench prompts name it in <uploaded_files>, Scale-SWE prompts say
    'The repository is located at `/workspace/<dir>`'."""
    m = re.search(r"located at `(/workspace/[^`\s]+)`", msgs[1].get("content") or "")
    return m.group(1).rstrip("/") if m else C.repo_dir_of(msgs)


def rewrite(text: str, wdir: str) -> str:
    return (text or "").replace(wdir + "/", "/workspace/").replace(wdir, "/workspace")


def our_command(cmd: str, wdir: str) -> str:
    c = re.sub(r"^\s*cd\s+" + re.escape(wdir) + r"/?\s*(&&|;)\s*", "", cmd)
    return rewrite(c, wdir).strip()


def strip_echo(cmd: str, out: str) -> str:
    """OpenHands echoes a multi-line command before its output WITHOUT the command's blank lines, and with extra blank
    lines after each heredoc terminator; remove the echo only when every non-blank command line is matched, in order,
    at the start of the output with nothing but blank lines between them (else keep the output)."""
    t = C.strip_echo(cmd, out)
    if t != out:
        return t
    want = [l.rstrip() for l in cmd.split("\n") if l.strip()]
    if len(want) < 2:
        return out
    got = out.split("\n")
    i = 0
    for w in want:
        while i < len(got) and not got[i].strip():
            i += 1
        if i == len(got) or got[i].rstrip() != w:
            return out
        i += 1
    return "\n".join(got[i:]).lstrip("\n")


def bash_result(cmd: str, out: str, wdir: str) -> str:
    if "timed out" in out[-300:].lower() and not C.EXIT_RE.search(out):
        raise C.Reject("command_timeout")
    codes = C.EXIT_RE.findall(out)
    code = int(codes[-1]) if codes else 0
    stripped = strip_echo(cmd, out)
    first = cmd.split("\n")[0].rstrip()
    if "\n" in cmd.strip() and len(first) > 12 and stripped.startswith(first):
        raise C.Reject("interleaved_echo")      # the shell ran part of the command before echoing the rest
    text = C.FOOTER_RE.sub("", stripped)
    text = rewrite(text, wdir)
    return run_ok(text) if code == 0 else run_error(text, "", code)


def edit_call(work: Path, rel: str, cur: str, new: str, creating: bool):
    """One teacher edit (cur -> new) as ONE edit-lines call: the smallest line range covering every change."""
    if creating:
        s, e, text = 1, 0, new[:-1] if new.endswith("\n") else new
    else:
        hunks = C.net_hunks(cur, new, gap=10 ** 9)
        if len(hunks) != 1:
            raise C.Reject("edit_no_change" if not hunks else "edit_not_one_region")
        s, e, lines = hunks[0]
        text = "\n".join(lines) + ("\n" if lines and lines[-1] == "" else "")
        if not lines and e < s:
            raise C.Reject("empty_insert")
        if lines == [""]:
            raise C.Reject("blank_line_replacement")
    out, err = C.run_edit_lines(work, rel, s, e, text)
    if out.startswith(("NOT APPLIED", "NOT CREATED", "REFUSED", "Bad range")):
        raise C.Reject("edit_lines_refused")
    got = (work / rel).read_text(encoding="utf-8")
    if got != new:
        raise C.Reject("edit_replay_mismatch")
    return {"skill_name": "edit-lines", "file_path": "scripts/edit_lines.py",
            "args": {"file": rel, "start": s, "end": e, "text": text}}, skill_result("edit-lines", "scripts/edit_lines.py", out, err)


def convert_one(row: dict, meta: dict, system_msg: str) -> dict:
    task = meta.get(row["instance_id"])
    if task is None:
        raise C.Reject("no_task_meta")
    repo, sha, problem = task
    msgs_in = row["messages"]
    wdir = repo_dir(msgs_in)
    # Open-SWE-Traces tool messages carry no tool_call_id: each call's output is the tool message right after it
    steps_in = []
    for i, m in enumerate(msgs_in):
        if m["role"] == "assistant" and m.get("tool_calls"):
            nxt = msgs_in[i + 1] if i + 1 < len(msgs_in) else None
            steps_in.append((m, (nxt.get("content") or "") if nxt and nxt["role"] == "tool" else None))
    asst = [m for m, _ in steps_in]
    if sum(len(m["tool_calls"]) for m in asst) > MAX_CALLS:
        raise C.Reject("too_many_calls")
    if any(len(m["tool_calls"]) > 1 for m in asst):
        raise C.Reject("parallel_calls")
    model_patch = ((row.get("metadata") or {}).get("model_patch") or {}).get("patch") or ""
    pfiles = patch_files(model_patch)
    if not pfiles:
        raise C.Reject("empty_model_patch")
    tree_files, tree_dirs = C.fetch_tree(repo, sha)
    tree_set = set(tree_files)
    state: dict[str, str] = {}

    def current(rel):
        if rel not in state:
            if rel not in tree_set:
                raise C.Reject("view_of_unknown_file")
            state[rel] = C.fetch_file(repo, sha, rel)
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(state[rel], encoding="utf-8", newline="")
        return state[rel]

    work = Path(tempfile.mkdtemp(prefix="o", dir=C.WORKROOT))
    try:
        C.git(work, "init", "-q")
        for f in sorted(pfiles & tree_set):
            current(f)
        C.git(work, "add", "-A")
        C.git(work, "commit", "-qm", "base", "--allow-empty")
        msgs = [{"role": "system", "content": system_msg},
                {"role": "user", "content": C.task_prompt(repo, problem, workspace_tree(tree_files, tree_dirs))}]
        cid, pending, finished = 0, "", False

        def add(name, args, result, thought):
            nonlocal cid
            # a teacher-typed workspace dir that is not the real one (e.g. a doubled repo name) does not exist for us
            if any(FOREIGN_WDIR.search(s) for s in (json.dumps(args), result, thought)):
                raise C.Reject("foreign_workspace_path")
            if LEAKED_MARKUP.search(thought):     # DeepSeek's own tool-call syntax inside its reasoning
                raise C.Reject("leaked_tool_markup")
            cid += 1
            msgs.append({"role": "assistant", "content": None, "reasoning_content": thought,
                         "reasoning_source": "teacher" if thought else "teacher_silent",
                         "tool_calls": [C.call(name, args, f"call_{cid}")]})
            msgs.append({"role": "tool", "tool_call_id": f"call_{cid}", "content": result})

        for m, out in steps_in:
            tc = m["tool_calls"][0]
            name = tc["function"]["name"]
            try:
                a = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
                raise C.Reject("bad_arguments")
            if out is None and name != "finish":
                raise C.Reject("call_without_output")
            out = out or ""
            thought = rewrite((m.get("reasoning_content") or "").strip() or (m.get("content") or "").strip(), wdir)
            if name == "think":
                pending = (pending + "\n\n" + rewrite(str(a.get("thought", "")), wdir)).strip()
                continue
            if pending:
                thought, pending = (pending + "\n\n" + thought).strip(), ""
            if name == "execute_bash":
                if str(a.get("is_input", "")).lower() == "true":
                    raise C.Reject("interactive_input")
                cmd = str(a.get("command", ""))
                # SWE-rebench images install the package from a second copy at /<repo>; runs that find and patch it
                # debug an environment quirk the scorer does not have (and edit outside our tools)
                if re.search(r"(?<![\w./-])/" + re.escape(repo.split("/")[-1]) + r"(?![\w.-])", cmd):
                    raise C.Reject("installed_copy_outside_workspace")
                # Scale-SWE images ship a venv inside the repo; the scorer's workspace has none
                if IN_REPO_VENV.search(cmd):
                    raise C.Reject("in_repo_venv")
                ours = our_command(cmd, wdir)
                if not ours:
                    raise C.Reject("empty_command")
                add("run_command", {"command": ours}, bash_result(cmd, out, wdir), thought)
            elif name == "str_replace_editor":
                op, rel = a.get("command"), C.relpath(a.get("path", ""), wdir)
                if op == "view":
                    if rel in ("", ".") or rel in tree_dirs:
                        raise C.Reject("view_of_directory")
                    lines = current(rel).split("\n")
                    if lines and lines[-1] == "":
                        lines = lines[:-1]
                    vr = a.get("view_range")
                    if isinstance(vr, list) and len(vr) == 2:
                        lo, hi = int(vr[0]), (len(lines) if int(vr[1]) == -1 else int(vr[1]))
                        cmd = f"nl -ba {rel} | sed -n '{lo},{hi}p'"
                    else:
                        lo, hi, cmd = 1, len(lines), f"nl -ba {rel}"
                    add("run_command", {"command": cmd}, run_ok(nl_ba(lines, lo, hi)), thought)
                elif op in ("str_replace", "insert", "create"):
                    if TEST_PATH.search(rel) or rel not in pfiles:
                        raise C.Reject("editor_edit_outside_patch")
                    if any(s in out for s in EDITOR_FAILED):
                        raise C.Reject("teacher_editor_call_failed")
                    creating = op == "create"
                    if creating:
                        if rel in tree_set or rel in state:
                            raise C.Reject("create_over_existing")
                        new = str(a.get("file_text", ""))
                        if not new.endswith("\n"):
                            new += "\n"
                        cur = ""
                    else:
                        cur = current(rel)
                        if op == "str_replace":
                            old, rep = str(a.get("old_str", "")), str(a.get("new_str", ""))
                            if not old or cur.count(old) != 1:
                                raise C.Reject("str_replace_not_unique")
                            new = cur.replace(old, rep, 1)
                        else:
                            n = int(a.get("insert_line", -1))
                            ls = cur.split("\n")
                            if n < 0 or n > len(ls):
                                raise C.Reject("insert_out_of_range")
                            add_lines = str(a.get("new_str", "")).split("\n")
                            new = "\n".join(ls[:n] + add_lines + ls[n:])
                    call_args, result = edit_call(work, rel, cur, new, creating)
                    state[rel] = new
                    add("run_skill_script", call_args, result, thought)
                else:
                    raise C.Reject(f"editor_{op}")
            elif name == "finish":
                C.git(work, "add", "-N", ".")
                add("submit_patch", {}, submit_result(C.git(work, "diff", "--binary")), thought)
                finished = True
                break
            else:
                raise C.Reject(f"tool_{name}")
        if not finished:
            raise C.Reject("no_finish")
        # round trip: the replayed state of every patch file equals the teacher's model_patch applied to base
        exp = Path(tempfile.mkdtemp(prefix="x", dir=C.WORKROOT))
        try:
            C.git(exp, "init", "-q")
            for f in sorted(pfiles & tree_set):
                p = exp / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(C.fetch_file(repo, sha, f), encoding="utf-8", newline="")
            (exp / "teacher.patch").write_text(model_patch.rstrip("\n") + "\n", encoding="utf-8", newline="")
            ap = C.subprocess.run([C.GIT, "-c", "core.autocrlf=false", "apply", "teacher.patch"], cwd=exp,
                                  capture_output=True, text=True)
            if ap.returncode != 0:
                raise C.Reject("model_patch_does_not_apply")
            for f in pfiles:
                want = (exp / f).read_text(encoding="utf-8") if (exp / f).exists() else None
                if want != state.get(f):
                    raise C.Reject("final_state_differs_from_model_patch")
        finally:
            C.rmtree_force(exp)
        msgs.append({"role": "assistant", "content": None, "reasoning_content": "Done."})
        n_teacher = sum(1 for x in msgs if x.get("reasoning_source") == "teacher")
        return {"trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"], "repo": repo,
                "source": SOURCE, "fix_files": sorted(pfiles), "n_calls": cid, "n_reasoned": n_teacher,
                "complete": True, "per_step": True, "messages": msgs}
    finally:
        C.rmtree_force(work)


def candidates(shards, limit):
    for f in shards:
        for r in pq.read_table(f).to_pylist():
            if (r["language"] or "").lower() in ("python", "py") and r["resolved"] == 1 and not excluded(r["repo"]):
                yield r
                limit -= 1
                if limit == 0:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", default="submissions/v11-prompt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    C.BUNDLE = (C.ROOT / a.bundle).resolve()
    C.EDIT_LINES = C.BUNDLE / "skills" / "edit-lines" / "scripts" / "edit_lines.py"
    meta = load_meta(Path(a.meta))
    system_msg = C.system_message(C.BUNDLE)
    C.WORKROOT.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    print(f"task metadata for {len(meta)} instances", flush=True)

    def one(r):
        try:
            return convert_one(r, meta, system_msg), None
        except C.Reject as e:
            return None, f"reject:{e}"
        except Exception as e:
            return None, f"ERROR:{type(e).__name__}:{str(e)[-80:]}"

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = seen = 0
    left = a.limit
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as pool:
        for f in a.shards:                  # one shard in memory at a time: all 21 shards' rows do not fit in RAM
            rows = list(candidates([f], left))
            for rec, err in pool.map(one, rows):                     # results in input order: deterministic output
                if err:
                    stats[err] += 1
                else:
                    kept += 1
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            seen += len(rows)
            print(f"  {Path(f).name}: {len(rows)} resolved Python runs; total {kept} kept of {seen}", flush=True)
            del rows
            if a.limit:
                left = a.limit - seen
                if left <= 0:
                    break
    print(f"kept {kept} of {seen}; " + ", ".join(f"{k} {v}" for k, v in stats.most_common()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
