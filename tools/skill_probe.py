"""Run a submission's skill script through ADK's real run_skill_script path, locally.

Same chain as the scorer: SkillToolset -> RunSkillScriptTool -> wrapper code ->
AdkSandboxCodeExecutor -> `python3 <file>` in the sandbox. The sandbox here is a local
folder holding a task's source tree, so no GPU or Docker is needed.

Usage: C:/dev/gemma4-venv/Scripts/python tools/skill_probe.py <submission_dir> <tree_dir> <skill> <script> '<args json>'
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from adk_eval_core.sandbox import AdkSandboxCodeExecutor
from google.adk.skills import load_skill_from_dir
from google.adk.tools.skill_toolset import SkillToolset


class LocalSandbox:
    """Just enough of BaseSandbox for AdkSandboxCodeExecutor: write_file + run_command."""

    def __init__(self, work_dir: Path):
        self.work_dir = str(work_dir)

    def write_file(self, rel: str, content: str):
        Path(self.work_dir, rel).write_text(content, encoding="utf-8")

    def run_command(self, cmd: str, timeout: int = 300):
        argv = cmd.split()
        if argv[0] == "rm":
            Path(argv[-1].strip("'")).unlink(missing_ok=True)
            return SimpleNamespace(stdout="", stderr="", status="ok", exit_code=0)
        env = dict(os.environ, PYTHONPATH=self.work_dir, PWD=self.work_dir)
        r = subprocess.run([sys.executable, argv[1].strip("'")], cwd=self.work_dir, env=env,
                           capture_output=True, text=True, timeout=timeout)
        return SimpleNamespace(stdout=r.stdout, stderr=r.stderr, status="ok" if r.returncode == 0 else "error",
                               exit_code=r.returncode)


async def main(sub: str, tree: str, skill_name: str, script: str, args_json: str):
    skill = load_skill_from_dir(Path(sub, "skills", skill_name))
    executor = AdkSandboxCodeExecutor(sandbox=LocalSandbox(Path(tree)), timeout_seconds=240)
    toolset = SkillToolset(skills=[skill], code_executor=executor, script_timeout=240)
    tools = {t.name: t for t in await toolset.get_tools()}
    print("skill tools exposed to the model:", sorted(tools))
    ctx = SimpleNamespace(invocation_id="probe", _invocation_context=SimpleNamespace(agent=None))
    res = await tools["run_skill_script"].run_async(
        args={"skill_name": skill_name, "file_path": script, "args": json.loads(args_json)}, tool_context=ctx)
    out = res.get("stdout", "") if isinstance(res, dict) else str(res)
    print(f"status={res.get('status') if isinstance(res, dict) else '?'} stdout_chars={len(out)} stderr={str(res.get('stderr', ''))[:300] if isinstance(res, dict) else ''}")
    print(out)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:6]))
