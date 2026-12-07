"""Local check of the E1 replay branch of the notebook's scripted model (run with C:/dev/gemma4-venv/Scripts/python).

Feeds the FakeLlm the conversation states it will see in the notebook and checks it issues the recorded edits in order,
then submit_patch, then a closing text; and that a gold reference applies the patch and submits.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import build_eval_notebook as ben  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.genai import types  # noqa: E402


class ThreadDict(dict):
    def _d(self):
        return self


g = {"ThreadDict": ThreadDict, "json": json, "AGENT_DIR": Path("."), "MODEL_ID": "gemma-4-31b-it-qat-w4a16-ct"}
src = ben.FAKE_MODEL.split("models = ModelRegistry()")[0]   # the registry lines need the notebook's harness setup
exec(compile(src, "FAKE_MODEL", "exec"), g)
llm = g["FakeLlm"](model="gemma-4-31b-it-qat-w4a16-ct")
CURRENT = g["CURRENT"]


def request(n_results):
    contents = [types.Content(role="user", parts=[types.Part(text="issue")])]
    for k in range(n_results):
        contents.append(types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
            name="run_skill_script", response={"stdout": f"Replaced lines (result {k})"}))]))
    return LlmRequest(contents=contents)


async def step(n):
    out = []
    async for r in llm.generate_content_async(request(n)):
        p = r.content.parts[0]
        out.append((p.function_call.name, dict(p.function_call.args)) if p.function_call else ("text", p.text))
    return out[0]


edits = [["run_skill_script", {"skill_name": "edit-lines", "file_path": "scripts/edit_lines.py",
                               "args": {"file": "a.py", "start": 1, "end": 1, "text": "x = 1"}}],
         ["edit_file", {"filepath": "b.py", "old_string": "y", "new_string": "z"}]]
CURRENT.clear()
CURRENT.update(task={"patch": "--- a/a.py\n+++ b/a.py\n"}, mode="replay", kind="replay", edits=edits)
got = [asyncio.run(step(n)) for n in range(4)]
assert got[0] == ("run_skill_script", edits[0][1]), got[0]
assert got[1] == ("edit_file", edits[1][1]), got[1]
assert got[2][0] == "submit_patch", got[2]
assert got[3][0] == "text", got[3]
assert len(CURRENT["replay_obs"]) == 3, CURRENT["replay_obs"]
CURRENT.clear()
CURRENT.update(task={"patch": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a\n+b\n"}, mode="replay", kind="gold")
g0, g1, g2 = (asyncio.run(step(n)) for n in range(3))
assert g0[0] == "run_command" and "git apply" in g0[1]["command"] and "+b" in g0[1]["command"], g0
assert g1[0] == "submit_patch" and g2[0] == "text", (g1, g2)
print("REPLAY FAKE MODEL OK")
