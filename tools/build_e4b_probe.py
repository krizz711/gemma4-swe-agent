"""Build the small-model probe bundle: Gemma 4 E4B + omallo's LoRA distilled from the 31B (13 Nov 2026).

Why: the paper track (closed 12 Nov) showed no 31B change beating noise, but omallo's E4B adapter, trained on 485
resolved 31B trajectories, doubled E4B solves on held-out SWE-rebench tasks (9.7 -> 19.7 of 47, sign test p < 0.001).
The small-model prize ($10k, E2B/E4B only, private score, must be one of the two final picks) has a public top of 0.12.

The bundle copies the adapter's own evaluation setup, so the probe measures the adapter and nothing else:
- prompts/system.md: the system prompt from omallo's training traces (one prompt in all 801 rows), byte for byte;
- tools: the six stock tools their traces use; thinking 4096, temperature 0.2, 28 calls, 8 minutes (their paper);
- adapters/main_lora: their PEFT files, served at scale 1.0 (lora_alpha 16, r 16), as published.

Inputs (downloaded with the Kaggle CLI into an isolated folder, read as data only):
  C:/dev/g4-pub-1113/omallo/ds/training_data_gemma31b.jsonl   (dataset omallo/gemma4-swe-agent-lora-distillation)
  C:/dev/g4-pub-1113/omallo/adapter/x/                         (model omallo/gemma4-e4b-swe-agent-lora-from-31b, peft-lora-scale-1 v1)
Output: submissions/pub-e4b-omallo/ (gitignored like other public bundles); then run tools/compile_gate.py --zip.
Usage: python -I tools/build_e4b_probe.py
"""
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SRC = Path("C:/dev/g4-pub-1113/omallo")
OUT = HERE / "submissions" / "pub-e4b-omallo"

AGENT = """name: swe_agent
model: gemma-4-e4b-it-qat-w4a16-ct
adapter: main_lora
instruction: !include prompts/system.md
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
  - submit_patch
generate_content_config: !include configs/sampling.yaml
"""
SAMPLING = """temperature: 0.2
top_p: 0.95
max_output_tokens: 8192
thinking_config:
  thinking_budget: 4096
  include_thoughts: true
"""
EVAL = """evaluation:
  timeout_seconds: 240
  max_tool_calls: 28
  max_time_minutes: 8
  max_turns: 80
"""
ATTRIBUTION = """# Attribution
- adapters/main_lora: "Gemma 4 E4B SWE-agent LoRA (from 31B)" by omallo (Kaggle model omallo/gemma4-e4b-swe-agent-lora-from-31b,
  variation peft-lora-scale-1, version 1; Apache 2.0), unchanged. Paper-track writeup "Distilling a Gemma 4 SWE agent with LoRA".
- prompts/system.md: the agent prompt in omallo's published traces (dataset omallo/gemma4-swe-agent-lora-distillation, CC BY 4.0),
  itself derived from the Budget-Fit agent by Wilmer E. Henao (verracodeguacas, Apache 2.0).
- Budgets and sampling as described in that writeup. Packaged by Munal Singh (team OpenTech), 13 Nov 2026; nothing else changed.
"""


def main():
    rows = [json.loads(l) for l in open(SRC / "ds" / "training_data_gemma31b.jsonl", encoding="utf-8")]
    prompts = {next(s["message"] for s in r["trace"]["steps"] if s.get("source") == "system") for r in rows}
    assert len(prompts) == 1, f"expected one system prompt, found {len(prompts)}"
    prompt = prompts.pop()
    cfg = json.loads((SRC / "adapter" / "x" / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 16 and cfg["base_model_name_or_path"].endswith("gemma-4-e4b-it-qat-w4a16-ct"), cfg
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "prompts").mkdir(parents=True)
    (OUT / "configs").mkdir()
    (OUT / "adapters" / "main_lora").mkdir(parents=True)
    for rel, text in (("agent.yaml", AGENT), ("configs/sampling.yaml", SAMPLING), ("eval_config.yaml", EVAL),
                      ("prompts/system.md", prompt if prompt.endswith("\n") else prompt + "\n"), ("ATTRIBUTION.md", ATTRIBUTION)):
        (OUT / rel).write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(SRC / "adapter" / "x" / name, OUT / "adapters" / "main_lora" / name)
    w = (OUT / "adapters" / "main_lora" / "adapter_model.safetensors").read_bytes()
    print("wrote", OUT, "| prompt", len(prompt), "chars | adapter", len(w), "bytes sha256", hashlib.sha256(w).hexdigest()[:16])


if __name__ == "__main__":
    main()
