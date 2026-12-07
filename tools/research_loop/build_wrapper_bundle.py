"""Build a wrapper bundle on top of the champion: cf + one wrapper component, nothing else changed.

  check    cf whose single post-edit check ("run at most one focused check: pytest ... or python -c ...") is replaced by
           the deterministic check skill (wrapper/skills/check): same number of checks, an independent one.
The champion files (submissions/pub-cf, gitignored: public Apache-2.0 bundle) are copied, never edited in place.
Ablations of the check skill's parts are bundles built with --parts (e.g. --parts diff,complete).

Usage: python tools/research_loop/build_wrapper_bundle.py check [--parts diff,complete,regress] [--out submissions/cf-check]
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD_CHECK = "- After the edit, run at most one focused check: `pytest tests/test_file.py -k test_name -q` or `python -c \"...\"`."
NEW_CHECK = ("- After the edit, call the check skill once: run_skill_script with skill_name check and file_path scripts/check.py, "
             "no args. It lists what you changed, other places that may need the same change, and the result of the existing "
             "tests that import your changed modules.")
OLD_FAIL = "- If that check fails with an assertion about the behavior you changed, apply one `edit_file` using the assertion text, then stop testing."
NEW_FAIL = ("- If it shows a failing test about the code you changed, or a place that clearly needs the same change, apply one "
            "`edit_file` using that evidence, then stop checking.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("component", choices=["check"])
    ap.add_argument("--parts", default="diff,complete,regress")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "submissions" / f"cf-{a.component}"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "submissions" / "pub-cf", out)
    shutil.copytree(ROOT / "wrapper" / "skills" / "check", out / "skills" / "check")
    parts = {p.strip() for p in a.parts.split(",") if p.strip()}
    script = out / "skills" / "check" / "scripts" / "check.py"
    s = script.read_text(encoding="utf-8")
    s = re.sub(r"^DIFF, COMPLETE, REGRESS = .*$", f"DIFF, COMPLETE, REGRESS = {'diff' in parts}, {'complete' in parts}, "
               f"{'regress' in parts}", s, count=1, flags=re.M)
    script.write_text(s, encoding="utf-8", newline="\n")
    prompt = out / "prompts" / "system.md"
    p = prompt.read_text(encoding="utf-8")
    assert OLD_CHECK in p and OLD_FAIL in p, "cf's check step changed; update the builder"
    prompt.write_text(p.replace(OLD_CHECK, NEW_CHECK).replace(OLD_FAIL, NEW_FAIL), encoding="utf-8", newline="\n")
    y = out / "agent.yaml"
    yt = y.read_text(encoding="utf-8")
    if "skills:" not in yt:
        yt = yt.replace("generate_content_config:", "skills:\n  - skills/check\ngenerate_content_config:")
    y.write_text(yt, encoding="utf-8", newline="\n")
    (out / "ATTRIBUTION.md").write_text(
        "# Attribution\nprompts/system.md and the tool set: the contract-first agent by Hanh Tran (honghanhhh, Apache 2.0) on "
        "the Budget-Fit config of Wilmer E. Henao (verracodeguacas, Apache 2.0). Change by Munal Singh (Oct 2026): the "
        "post-edit check uses the deterministic check skill (skills/check) instead of a check the agent writes.\n",
        encoding="utf-8")
    print(f"wrote {out} (parts: {sorted(parts)})")


if __name__ == "__main__":
    main()
