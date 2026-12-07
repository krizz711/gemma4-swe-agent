"""Audit RFT1/2/3 and DPO v1 training data for the defects an external review raised (27 Oct), on the real archives.

P0-A run identity: rows are keyed (arm, task); if a key repeats across input archives with different outcomes, a solved
     run can mark a failed one as selected.
P0-B missing traces: a solved row with no recorded calls has zero calls, so it ranks first in the selector.
P0-C refused edits: edit_lines exits 0 when it refuses an edit (NOT APPLIED / REFUSED / Bad range ...), and the renderer
     masks only harness errors, so a refused edit inside a solved run is trained as a good step.
P1 repo aliases: reb_<owner>__<proj>_N and syn_pr_<proj>_N give different repo keys for the same project.
P1 activity labels: every run_skill_script counts as an edit, including edit_lines show mode and refused edits.
Usage: python tools/audit_training_data.py [--archive C:/dev/g4-rollouts]
"""
import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "train"))
from render_sft import ERROR_MARKERS, assign_chains, final_conversation, is_summary_call  # noqa: E402
from select_rft import held_out, repo_of  # noqa: E402

COLLECTION = ["g4-r3-5050-p1", "g4-r3-5050-p2", "g4-r3-5050-p3", "g4-r3-5050-p3b"]
SELECTIONS = {"RFT1": "v2_p123", "RFT2": "v3_understand", "RFT3": "v5_rft3"}
REFUSED = ("NOT APPLIED", "NOT CREATED", "REFUSED:", "Bad range ", "No such file:", "edit_lines needs args",
           "start and end must be line numbers")
SHOW = re.compile(r"lines \d+-\d+ of \d+:")


def steps_of(chains):
    """Every model step of a run once (dedup by tool-call id across compaction segments): (name, args, observation)."""
    seen, out = set(), []
    for ch in chains:
        conv = final_conversation(ch[-1])
        obs = {m.get("tool_call_id"): str(m.get("content", "")) for m in conv if m.get("role") == "tool"}
        for m in conv:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if tc.get("id") in seen:
                    continue
                seen.add(tc.get("id"))
                out.append((tc["function"]["name"], json.dumps(tc["function"].get("arguments")), obs.get(tc.get("id"), "")))
    return out


def classify(name, obs):
    if any(e in obs for e in ERROR_MARKERS) and '"error_type": "CommandError"' not in obs:
        return "harness error (already masked)"
    if obs.lstrip().startswith('{"error"') or '"error_code": "INVALID_ARGUMENTS"' in obs or "SKILL_NOT_FOUND" in obs:
        return f"malformed {name} call (NOT masked)"
    if not obs:
        return "no observation (run ended)"
    if name != "run_skill_script":
        return None
    if any(r in obs for r in REFUSED):
        return "refused edit (NOT masked)"
    if SHOW.search(obs):
        return "show mode (a read, labeled edit)"
    if "Replaced lines" in obs or "Created " in obs:
        return "applied edit"
    return "other skill output"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="C:/dev/g4-rollouts")
    a = ap.parse_args()
    arc = Path(a.archive)
    rows, runs, call_ids = {}, {}, {}
    for d in COLLECTION:
        rows[d] = [json.loads(l) for l in open(arc / d / "rows.jsonl", encoding="utf-8")]
        recs, ids = [], set()
        with gzip.open(arc / d / "calls.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("ok") and rec.get("run_id"):
                    ids.add(rec["run_id"])
                if rec.get("task") and rec.get("ok") and isinstance(rec.get("response"), dict) and not is_summary_call(rec):
                    recs.append(rec)
        call_ids[d] = ids
        runs[d], _, _ = assign_chains(recs)

    print("== P0-A: (arm, task) keys shared by several input archives")
    where = collections.defaultdict(list)
    for d, rs in rows.items():
        for r in rs:
            where[(r["arm"], r["id"])].append((d, bool(r.get("resolved"))))
    dup = {k: v for k, v in where.items() if len(v) > 1}
    mixed = {k: v for k, v in dup.items() if len({o for _, o in v}) > 1}
    print(f"  {len(where)} keys, {len(dup)} repeated across archives, {len(mixed)} with different outcomes")

    print("== P0-B: solved rows without any recorded call")
    nocall = {(r["arm"], r["id"]) for d, rs in rows.items() for r in rs if r.get("resolved") and r.get("run_id") not in call_ids[d]}
    print(f"  {len(nocall)} solved rows have no calls")

    print("== P0-C + P1 labels: edit-lines outcomes inside the runs each RFT trained on")
    for name, v in SELECTIONS.items():
        sel = {(r["arm"], r["id"]) for r in map(json.loads, open(ROOT / "research" / "rft" / v / "rows_selected.jsonl", encoding="utf-8"))
               if r.get("resolved")}
        c, n_steps, runs_hit = collections.Counter(), 0, 0
        for d in COLLECTION:
            for key, chains in runs[d].items():
                if (key[0] or "main", key[1]) not in sel:
                    continue
                st = steps_of(chains)
                n_steps += len(st)
                kinds = [classify(nm, ob) for nm, _, ob in st]
                c.update(k for k in kinds if k)
                runs_hit += any(k and "NOT masked" in k for k in kinds)
        print(f"  {name}: {len(sel)} selected runs, {n_steps} steps; skill calls {dict(c)}; "
              f"runs with an unmasked bad step: {runs_hit}; selected keys lacking calls: {len(sel & nocall)}; "
              f"selected keys with mixed outcomes across archives: {len(sel & set(mixed))}")

    print("== DPO v1: refused edits on the CHOSEN side (pairs keep the first segment)")
    pairs = [json.loads(l) for l in open(ROOT / "research" / "dpo" / "v1_wide" / "train.jsonl", encoding="utf-8")]
    chosen = collections.Counter((p["chosen_run"][0], p["chosen_run"][1], p["task"]) for p in pairs)
    hit = 0
    for (src, arm, task), n in chosen.items():
        if src in runs and (arm, task) in runs[src]:
            st = steps_of(runs[src][(arm, task)][:1])
            hit += n * any("NOT masked" in (classify(nm, ob) or "") for nm, _, ob in st)
    print(f"  {sum(chosen.values())} pairs; collection-sourced chosen runs with an unmasked bad step in segment 0: {hit} pairs "
          f"(public-eval sources not scanned here)")

    print("== P1: repo aliases across the held-out split")
    norm = lambda t: re.sub(r"[^a-z0-9]", "", repo_of(t).split("__")[-1].lower())
    tasks = {r["id"] for rs in rows.values() for r in rs}
    by = collections.defaultdict(set)
    for t in tasks:
        by[norm(t)].add("held" if held_out(repo_of(t), 0.2) else "train")
    both = sorted(k for k, s in by.items() if len(s) > 1)
    print(f"  {len(by)} normalized projects; in BOTH held-out and training under different keys: {both or 'none'}")


if __name__ == "__main__":
    main()
