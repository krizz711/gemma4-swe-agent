"""Tests for convert_os.py (Open-SWE-Traces 1:1 conversion).

Unit: echo stripping (OpenHands drops blank lines from the echo), command and path rewriting, exit codes and footer
removal, the 5000-char cut, and each editor operation as ONE real edit-lines call that reproduces the teacher's file.
Corpus (optional, a converted jsonl): no OpenHands markers, no /workspace/<dir> paths and no echoed commands left in any
output, every step tagged teacher/teacher_silent with reasoning exactly when 'teacher', and one submit_patch at the end.
Usage: python tools/teacher/test_convert_os.py [converted_os.jsonl]
"""
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert as C  # noqa: E402
import convert_os as O  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def unit():
    W = "/workspace/owner__repo__1.0"
    cmd = 'cd ' + W + ' && python -c "\nimport x\n\nprint(1)\n"'
    out = 'cd ' + W + ' && python -c "\nimport x\nprint(1)\n"\n1\n[The command completed with exit code 0.]\n[Current working directory: ' + W + ']\n[Python interpreter: /usr/bin/python]\n[Command finished with exit code 0]'
    check(O.strip_echo(cmd, out).startswith("1\n"), "echo without the command's blank lines is removed")
    check(O.strip_echo("ls -la", "total 4\n") == "total 4\n", "single-line command: output kept as is")
    hd = "cd /tmp && cat > a.py << 'EOF'\nimport x\n\n\ndef f():\n    pass\nEOF\npython a.py"
    hd_out = "cd /tmp && cat > a.py << 'EOF'\nimport x\ndef f():\n    pass\nEOF\n\n\n\npython a.py\nTraceback (most recent call last):"
    check(O.strip_echo(hd, hd_out) == "Traceback (most recent call last):", "heredoc echo with extra blank lines removed")
    partial = 'cd ' + W + ' && python -c "\nimport y\n1'
    check(O.strip_echo(cmd, partial) == partial, "an output that only starts like the command is kept whole")
    check(O.our_command(cmd, W) == 'python -c "\nimport x\n\nprint(1)\n"', "leading cd <wdir> && is dropped")
    check(O.our_command("cd " + W + "; ls " + W + "/src", W) == "ls /workspace/src", "cd <wdir>; and paths rewritten")
    r = json.loads(O.bash_result(cmd, out, W))
    check(r["status"] == "ok" and r["stdout"].strip() == "1" and "[" not in r["stdout"], "exit 0 -> run_ok, footer gone")
    bad = "boom\n[The command completed with exit code 2.]\n[Current working directory: " + W + "]"
    r = json.loads(O.bash_result("false", bad, W))
    check(r["status"] == "error" and r["details"]["exit_code"] == 2 and r["details"]["stdout"].strip() == "boom",
          "exit 2 -> run_error with the code")
    r = json.loads(O.bash_result("cat big", "x" * 9000 + "\n[Command finished with exit code 0]", W))
    check(len(r["stdout"]) == 5000, "output cut at the harness's 5000 chars")
    check(json.loads(O.bash_result("ls " + W, W + "/a.py\n[Command finished with exit code 0]", W))["stdout"].startswith("/workspace/a.py"),
          "paths in outputs rewritten to /workspace")
    try:
        O.bash_result(hd + "\necho done", "cd /tmp && cat > a.py << 'EOF'\nimport x\nTraceback\necho done\ndone", W)
        check(False, "an echo interleaved with output rejects the run")
    except C.Reject as e:
        check(str(e) == "interleaved_echo", f"an echo interleaved with output rejects the run ({e})")
    try:
        O.bash_result("sleep 999", "partial\nCommand timed out after 120 seconds", W)
        check(False, "a timed-out command rejects the run")
    except C.Reject:
        check(True, "a timed-out command rejects the run")


def edits():
    C.BUNDLE = (C.ROOT / "submissions" / "v11-prompt").resolve()
    C.EDIT_LINES = C.BUNDLE / "skills" / "edit-lines" / "scripts" / "edit_lines.py"
    work = Path(tempfile.mkdtemp())
    (work / "pkg").mkdir()
    base = "def f(x):\n    if x:\n        return 1\n    return 0\n\n\ndef g():\n    pass\n"
    (work / "pkg/m.py").write_text(base, encoding="utf-8", newline="")
    cases = [
        ("str_replace", base.replace("        return 1\n", "        return 2\n"), False),
        ("multi-line str_replace", base.replace("    if x:\n        return 1\n", "    if x is None:\n        raise ValueError('x')\n    if x:\n        return 1\n"), False),
        ("insert after line 4", "\n".join(base.split("\n")[:4] + ["    # done"] + base.split("\n")[4:]), False),
        ("deletion", base.replace("\n\ndef g():\n    pass\n", "\n"), False),
    ]
    cur = base
    for name, new, creating in cases:
        (work / "pkg/m.py").write_text(cur, encoding="utf-8", newline="")
        try:
            args, res = O.edit_call(work, "pkg/m.py", cur, new, creating)
            ok = (work / "pkg/m.py").read_text(encoding="utf-8") == new and json.loads(res)["status"] in ("success", "warning")
            check(ok and args["args"]["file"] == "pkg/m.py", f"{name}: one edit-lines call reproduces the file")
        except C.Reject as e:
            check(False, f"{name}: {e}")
    new_file = "def h():\n    return 3\n"
    args, res = O.edit_call(work, "pkg/new.py", "", new_file, True)
    check((work / "pkg/new.py").read_text(encoding="utf-8") == new_file and args["args"]["start"] == 1
          and args["args"]["end"] == 0, "create: start 1, end 0, file reproduced")
    try:
        O.edit_call(work, "pkg/m.py", base, base, False)
        check(False, "a no-op edit is rejected")
    except C.Reject as e:
        check(str(e) == "edit_no_change", f"a no-op edit is rejected ({e})")
    broken = base.replace("    return 0\n", "    return (0\n")
    (work / "pkg/m.py").write_text(base, encoding="utf-8", newline="")
    try:
        O.edit_call(work, "pkg/m.py", base, broken, False)
        check(False, "an edit that breaks compilation is rejected (edit-lines refuses it)")
    except C.Reject as e:
        check(str(e) == "edit_lines_refused", f"an edit that breaks compilation is rejected ({e})")


def corpus(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    marker = re.compile(r"\[(The command completed with exit code|Command finished with exit code|Current working directory)")
    wdir = re.compile(r"/workspace/[\w.-]+__[\w.-]+__\d")
    bad_out = bad_path = bad_echo = bad_src = bad_end = 0
    for r in recs:
        msgs = r["messages"]
        calls = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
        for i, m in enumerate(msgs):
            if m["role"] == "tool":
                bad_out += bool(marker.search(m["content"]))
                bad_path += bool(wdir.search(m["content"]))
                prev = msgs[i - 1]["tool_calls"][0]["function"]
                if prev["name"] == "run_command":
                    c = json.loads(prev["arguments"])["command"]
                    first = c.split("\n")[0]
                    out = json.loads(m["content"])
                    so = out.get("stdout") or (out.get("details") or {}).get("stdout") or ""
                    bad_echo += len(c.split("\n")) > 1 and so.startswith(first) and len(first) > 12
        for m in calls:
            src, th = m.get("reasoning_source"), (m.get("reasoning_content") or "").strip()
            bad_src += not ((src == "teacher" and th) or (src == "teacher_silent" and not th))
            bad_src += bool(O.LEAKED_MARKUP.search(th))
            bad_path += bool(wdir.search(th)) + bool(wdir.search(m["tool_calls"][0]["function"]["arguments"]))
        bad_end += calls[-1]["tool_calls"][0]["function"]["name"] != "submit_patch" or sum(
            m["tool_calls"][0]["function"]["name"] == "submit_patch" for m in calls) != 1
    n = len(recs)
    check(n > 0, f"corpus: {n} conversations")
    check(bad_out == 0, f"corpus: no OpenHands markers in outputs ({bad_out})")
    check(bad_path == 0, f"corpus: no /workspace/<dir> paths left in outputs or reasoning ({bad_path})")
    check(bad_echo == 0, f"corpus: no echoed multi-line commands left in outputs ({bad_echo})")
    check(bad_src == 0, f"corpus: every step is teacher (with reasoning, no leaked tool markup) or teacher_silent ({bad_src})")
    check(bad_end == 0, f"corpus: exactly one submit_patch, as the last call ({bad_end})")


if __name__ == "__main__":
    unit()
    edits()
    if len(sys.argv) > 1:
        corpus(sys.argv[1])
    print("PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    sys.exit(1 if FAILS else 0)
