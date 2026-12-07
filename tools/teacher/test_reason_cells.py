"""Dry-run the stage-B notebook's REASON cell locally with stubbed model calls, covering every path.

Six conversations, each forced down one path by the stubs:
  natural       the model's own call matches the teacher's            -> kept, source natural
  hinted        own call wrong; with the note the call matches, and the thought leads to it (follow) -> kept, hinted
  prefilled     natural and hinted wrong; prefill() gives a clean thought that leads to the call -> kept, prefilled
  all_fail      every attempt fails (the prefilled thought leaks the note) -> dropped (DIAG off) / kept complete:false (DIAG on)
  follow_fail   clean prefilled thoughts, but the call after them is not the teacher's, on all N_PREFILL tries -> as all_fail
  api_error     ask() raises                                          -> not written, error counted
Checks: tool results are byte-identical to the input, the planning note never reaches stored messages, every kept
complete conversation has reasoning + a known source on every tool step, and the attempt log covers every attempt.
Usage: python tools/teacher/test_reason_cells.py research/teacher/converted_sample.jsonl
"""
import collections
import json
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_reason_notebook as B  # noqa: E402

class StubTok:
    """Stand-in for the model tokenizer: the helpers only need the thought-opener ids and the close id."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [100, 45518, 107]}

    def convert_tokens_to_ids(self, t):
        return 101


PATHS = ["natural", "hinted", "prefilled", "all_fail", "follow_fail", "api_error", "flaky"]
sys.path.insert(0, str(HERE))
from consistency import kind as _kind  # noqa: E402


def B_kind(m):
    f = m["tool_calls"][0]["function"]
    return _kind({"name": f["name"], "arguments": f["arguments"]})[0]
N_PREFILL = 3


def run(convs, diag: bool, work: Path | None = None, per_step: bool = False):
    work = work or Path(tempfile.mkdtemp())
    (work / "conv.jsonl").write_text("".join(json.dumps(c) + "\n" for c in convs), encoding="utf-8")
    (work / "tools.json").write_text("[]")
    cons = (HERE / "consistency.py").read_text(encoding="utf-8").split('"""', 2)[2].replace(
        "from __future__ import annotations\n", "")
    code = B.REASON.replace("/kaggle/working/", str(work).replace("\\", "/") + "/")
    code = code.replace("next(iter(glob.glob(f'/kaggle/input/**/{DATA_FILE}', recursive=True)))", repr(str(work / "conv.jsonl")))
    code = code.replace("next(iter(glob.glob(f'/kaggle/input/**/{TOOLS_FILE}', recursive=True)))", repr(str(work / "tools.json")))
    head = code.split("with ThreadPoolExecutor(CONC) as ex:")[0]        # everything except the pool run
    fake_time = types.SimpleNamespace(time=time.time, sleep=lambda s: None)    # the step retry must not really wait
    g = {"__name__": "nb", "json": json, "time": fake_time, "Path": Path, "glob": None, "T0": time.time(),
         "MAX_CONVS": 99, "SKIP": 0,
         "SHARD_I": 0, "SHARD_N": 1, "DIAG": diag, "PER_STEP": per_step, "N_NATURAL": 2, "N_FOLLOW": 2,
         "N_PREFILL": N_PREFILL,
         "TEMP": 0.6, "CONC": 1, "SESSION_CAP_S": 3600,
         "MODEL_ID": "stub", "urllib": None, "TOK": StubTok()}
    exec("import collections\n" + cons, g)
    exec(head, g)
    path_of = {c["instance_id"]: c["_path"] for c in convs}

    def teacher_next(msgs):
        # at step 0 the planning note is appended to the issue message itself, so compare without it
        user = str(msgs[1]["content"]).split("\n\n(Planning note")[0]
        for c in convs:
            if c["messages"][1]["content"] == user:
                tc = c["messages"][len(msgs)]["tool_calls"][0]["function"]
                return c["instance_id"], {"name": tc["name"], "arguments": tc["arguments"]}

    flaky_failed = set()

    def stub_ask(msgs, n, temp):
        cid, teacher = teacher_next(msgs)
        p = path_of[cid]
        noted = "Planning note" in json.dumps(msgs[-1])
        if p == "api_error":
            raise ConnectionError("stub: server down")
        if p == "flaky" and cid not in flaky_failed:      # one transient error, then the server answers
            flaky_failed.add(cid)
            raise TimeoutError("stub: one slow request")
        if p in ("natural", "flaky") or (p == "hinted" and noted):
            return [("Looking at the issue, this is the right next step.", teacher)] * n
        return [("Let me look elsewhere first.", {"name": "run_command", "arguments": {"command": "ls"}})] * n

    def stub_prefill(ctx, teacher):
        cid, _ = teacher_next(ctx)
        if path_of[cid] in ("prefilled", "follow_fail"):
            return "The parser drops the field here, so I will change these lines to keep it.", "stop"
        return "As the planning note says, the next call is this one.", "stop"

    def stub_follow(ctx, thought, n):
        # the note must never reach the follow context: it is the true context plus the thought only
        assert "Planning note" not in json.dumps(ctx), "follow() got the noted context"
        cid, teacher = teacher_next(ctx)
        if path_of[cid] in ("hinted", "prefilled"):
            return [dict(teacher)] * n
        return [{"name": "run_command", "arguments": json.dumps({"command": "ls"})}] * n
    # as_sent() must mirror the scorer's requests: thoughts in BOTH fields, bookkeeping keys removed
    probe = [{"role": "assistant", "content": None, "reasoning_content": "T", "reasoning_source": "natural",
              "tool_calls": []}, {"role": "tool", "content": "x"}]
    sent = g["as_sent"](probe)
    assert sent[0]["reasoning"] == "T" and sent[0]["reasoning_content"] == "T" and "reasoning_source" not in sent[0], sent
    assert "reasoning" not in sent[1] and probe[0].get("reasoning") is None, "as_sent must not mutate its input"
    g["ask"], g["prefill"], g["follow"] = stub_ask, stub_prefill, stub_follow
    # follows() must not be vacuous: an empty or short sample list is a failure, not a pass
    t0 = {"name": "submit_patch", "arguments": "{}"}
    assert not g["follows"](t0, [], ()) and not g["follows"](t0, [t0], ()) and g["follows"](t0, [t0, t0], ())
    for c in g["CONVS"]:
        g["process"](c)
    g["OUT"].close(); g["STEPS"].close(); g["ATT"].close()
    out = [json.loads(l) for l in open(work / "reasoned.jsonl", encoding="utf-8")]
    att = [json.loads(l) for l in open(work / "reason_attempts.jsonl", encoding="utf-8")]
    return out, att, g["STATS"]


def main() -> int:
    base = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")][:len(PATHS)]
    convs = []
    for c, p in zip(base, PATHS):
        c = dict(c, _path=p)
        convs.append(c)
    ok = True
    for diag in (False, True):
        out, att, stats = run(convs, diag)
        got = {o["instance_id"]: o for o in out}
        by_path = {c["_path"]: c for c in convs}
        exp_kept = {"natural", "hinted", "prefilled", "flaky"} | ({"all_fail", "follow_fail"} if diag else set())
        kept_paths = {o["_path"] for o in out}
        print(f"DIAG={diag}: kept {sorted(kept_paths)}; stats {dict(stats)}")
        ok &= kept_paths == exp_kept
        for o in out:
            orig = by_path[o["_path"]]
            for a, b in zip(o["messages"], orig["messages"]):
                if a["role"] == "tool" and a["content"] != b["content"]:
                    ok = False; print("  tool result changed", o["_path"])
            if "Planning note" in json.dumps(o["messages"]):
                ok = False; print("  note leaked into stored messages", o["_path"])
            srcs = {m.get("reasoning_source") for m in o["messages"] if m["role"] == "assistant" and m.get("tool_calls")}
            if o["complete"]:
                want = {"natural" if o["_path"] == "flaky" else o["_path"]}
                if srcs != want or any(not m.get("reasoning_content") for m in o["messages"]
                                       if m["role"] == "assistant" and m.get("tool_calls")):
                    ok = False; print("  wrong sources/reasoning", o["_path"], srcs)
            elif o["_path"] not in ("all_fail", "follow_fail"):
                ok = False; print("  unexpected incomplete", o["_path"])
        ok &= stats.get("error:ConnectionError", 0) >= 1
        # a persistent error is retried once, then the conversation is given up; a transient one is survived
        ok &= stats.get("error_retried", 0) >= 2 and stats.get("error", 0) == 1 and stats.get("error:TimeoutError", 0) == 1
        modes = collections.Counter(a["mode"] for a in att)
        ok &= all(modes[m] > 0 for m in ("natural", "hinted", "prefilled"))
        print(f"  attempt log modes {dict(modes)}")
        # follow_fail: every prefill try is clean but rejected by the follow check, and all N_PREFILL tries are made
        ff = by_path["follow_fail"]["instance_id"]
        first = min(a["step"] for a in att if a["id"] == ff)
        tries = [a for a in att if a["id"] == ff and a["step"] == first and a["mode"] == "prefilled"]
        ff_ok = (len(tries) == N_PREFILL and all(a["basic_ok"] and not a["consistent"] and len(a["follow"]) == 2
                                                 for a in tries))
        print(f"  follow_fail: {len(tries)} prefill tries at the first step, all clean and all rejected ->",
              "OK" if ff_ok else "FAIL")
        ok &= ff_ok
        # an accepted assisted thought records the calls that followed it
        acc = [a for a in att if a["mode"] in ("hinted", "prefilled") and a["consistent"]]
        ok &= bool(acc) and all(len(a["follow"]) == 2 for a in acc)
    # PER_STEP: every conversation is kept; a step without a passing thought keeps an untrained context thought
    out, att, stats = run(convs, False, per_step=True)
    got = {o["_path"]: o for o in out}
    ps_ok = set(got) == {"natural", "hinted", "prefilled", "all_fail", "follow_fail", "flaky"} and all(o["per_step"] for o in out)
    for p, o in got.items():
        tool_steps = [m for m in o["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        kinds = [B_kind(m) for m in tool_steps]
        # expected source per step: the path's own source, except that repro-script steps only ever get a context
        # thought in PER_STEP mode unless Gemma wrote that script itself (natural), and failing paths are context
        want = [("natural" if p == "flaky" else p) if (p in ("natural", "flaky") or (p in ("hinted", "prefilled") and k != "script_write")) else "context"
                for k in kinds]
        have = [m.get("reasoning_source") for m in tool_steps]
        good = have == want and o["complete"] == all(w != "context" for w in want)
        good &= all((m.get("reasoning_content") or "").strip() for m in tool_steps)       # no thought-less history
        good &= not any(x in json.dumps(o["messages"]).lower() for x in ("planning note", "not part of the tool output"))
        if not good:
            print("  PER_STEP mismatch", p, list(zip(kinds, have, want))[:12])
        ps_ok &= good
    print(f"PER_STEP: kept {sorted(got)}; context steps "
          f"{sum(m.get('reasoning_source') == 'context' for o in out for m in o['messages'])} ->", "OK" if ps_ok else "FAIL")
    ok &= ps_ok
    # re-running the cell in the SAME working directory must not duplicate records
    same = Path(tempfile.mkdtemp())
    run(convs, False, same)
    out2, att2, _ = run(convs, False, same)
    ids = [o["instance_id"] for o in out2]
    rerun_ok = len(ids) == len(set(ids)) == 4
    print(f"re-run in the same directory: {len(ids)} records, {len(set(ids))} distinct ->", "OK" if rerun_ok else "DUPLICATED")
    ok &= rerun_ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
