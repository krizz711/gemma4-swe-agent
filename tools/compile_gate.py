"""Compile gate: compile a submission folder exactly the way the scorer does, with no GPU.

Runs the official adk-submission compiler (same calls as swegemma/harness/agent_runner.py)
with inert tool bindings and an unreachable model endpoint, then prints the agent tree and
how much of the 32k context the static prompt already uses.

Usage:  C:/dev/gemma4-venv/Scripts/python tools/compile_gate.py <submission_dir> [--zip out.zip]
Exit code 0 = would compile on the scorer; non-zero = it would not.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

from adk_eval_core.sandbox import AdkSandboxCodeExecutor
from adk_submission import ModelRegistry, ToolRegistry, compile_submission, discover_adapters, validate_directory
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES, build_submission_limits
try:   # swegemma <= 0.2.10
    from swegemma.models.discovery import validate_single_declared_model
except ImportError:   # swegemma 0.2.11 dropped it; the model rule is still one declared model, checked here
    from adk_submission.discovery import discover_declared_models

    def validate_single_declared_model(root):
        declared = sorted({m.strip() for m in discover_declared_models(root)})
        if len(declared) != 1:
            raise ValueError(f"expected exactly one declared model, found {declared}")
        return declared[0]

MODEL = "gemma-4-31b-it-qat-w4a16-ct"
# The host allowed the smaller QAT variants on 11 Oct 2026 (one model per bundle); E2B/E4B also qualify for the small-model prize.
ALLOWED_MODELS = {MODEL, "gemma-4-12b-it-qat-w4a16-ct", "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct"}
HARNESS_TOOLS = [
    "run_command", "submit_patch", "get_status", "read_file", "edit_file", "write_file",
    "get_code_neighbors", "search_similar_code", "get_code_subgraph",
]
CONTEXT_TOKENS = 32_768
CHARS_PER_TOKEN = 3.5  # rough for English + code under the Gemma tokenizer


def _stub(name):
    def tool(**kwargs):  # never called: the gate only compiles
        raise RuntimeError(f"{name} is a compile-gate stub")
    tool.__name__ = name
    return tool


def _walk(agent, depth=0, out=None):
    out = [] if out is None else out
    tools = []
    for t in getattr(agent, "tools", []) or []:
        tools.append(getattr(t, "name", None) or getattr(t, "__name__", None) or type(t).__name__)
    instr = getattr(agent, "instruction", "") or ""
    cfg = getattr(agent, "generate_content_config", None)
    out.append({
        "depth": depth,
        "name": agent.name,
        "class": type(agent).__name__,
        "model": str(getattr(getattr(agent, "model", None), "model", getattr(agent, "model", ""))),
        "tools": tools,
        "instruction_chars": len(instr) if isinstance(instr, str) else -1,
        "gen_config": cfg.model_dump(exclude_none=True) if cfg is not None else None,
    })
    for sub in getattr(agent, "sub_agents", []) or []:
        _walk(sub, depth + 1, out)
    for t in getattr(agent, "tools", []) or []:
        inner = getattr(t, "agent", None)
        if inner is not None:
            _walk(inner, depth + 1, out)
    return out


def check_zip_rules(root: Path) -> list[str]:
    problems, total = [], 0
    for p in root.rglob("*"):
        if p.is_symlink():
            problems.append(f"symlink not allowed: {p}")
        if p.is_file():
            total += p.stat().st_size
            if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS:
                problems.append(f"extension not allowed: {p.relative_to(root)}")
    if total > MAX_SUBMISSION_SIZE_BYTES:
        problems.append(f"too big: {total} bytes")
    for root_name in ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml"):
        if (root / root_name).exists():
            break
    else:
        problems.append("no root agent.yaml")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission_dir")
    ap.add_argument("--zip", help="also write a scorer-ready zip (files only, agent.yaml at root)")
    a = ap.parse_args()
    root = Path(a.submission_dir).resolve()

    problems = check_zip_rules(root)
    if problems:
        print("FAIL packaging:", *problems, sep="\n  ")
        return 2

    limits, gen_constraints = build_submission_limits()
    validate_directory(root, limits=limits)
    declared = validate_single_declared_model(root)
    if declared not in ALLOWED_MODELS:
        print(f"FAIL model: declared {declared!r}, scorer only allows {sorted(ALLOWED_MODELS)}")
        return 3

    tools = ToolRegistry()
    for name in HARNESS_TOOLS:
        tools.register(name, _stub(name))
    models = ModelRegistry()
    models.register(declared, LiteLlm(model="openai/" + declared, api_base="http://127.0.0.1:9/v1", api_key="x"))
    adapters = discover_adapters(str(root), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    for info in getattr(adapters, "adapters", {}).values() if hasattr(adapters, "adapters") else []:
        models.register(info.name, LiteLlm(model="openai/" + info.name, api_base="http://127.0.0.1:9/v1", api_key="x"))

    executor = AdkSandboxCodeExecutor(sandbox=None, timeout_seconds=300)
    agent = compile_submission(
        submission_dir=root, tool_registry=tools, model_registry=models,
        code_executor=executor, script_timeout=300, limits=limits,
        generation_constraints=gen_constraints, adapter_manifest=adapters,
        adapter_resolver_fn=lambda base, info: LiteLlm(model="openai/" + info.name, api_base="http://127.0.0.1:9/v1", api_key="x"),
    )

    tree = _walk(agent)
    print(f"OK compiled: root={agent.name} agents={len(tree)} adapters={list(getattr(adapters, 'adapters', {}) or [])}")
    for node in tree:
        print(f"{'  ' * node['depth']}- {node['name']} [{node['class']}] tools={node['tools']}")
        print(f"{'  ' * node['depth']}  instruction ~{node['instruction_chars'] / CHARS_PER_TOKEN:,.0f} tok; gen={json.dumps(node['gen_config'])}")
    root_instr = tree[0]["instruction_chars"]
    print(f"static root prompt ~{root_instr / CHARS_PER_TOKEN:,.0f} of {CONTEXT_TOKENS:,} tokens (excl. tool schemas + task prompt)")

    if a.zip:
        out = Path(a.zip)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(root).as_posix())
        print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
