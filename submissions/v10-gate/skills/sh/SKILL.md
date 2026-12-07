---
name: sh
description: The only way to run shell commands. Runs one command with bash in the repository root (search, read code with nl -ba, run python or pytest, git diff) and prints its output. It also keeps count of your calls and says when it is time to edit.
---

# sh

Run the script with `run_skill_script`. Set `skill_name` to the text sh, set `file_path` to the single text value scripts/sh.py (one string, never a list), and put the command in `args` as an object with the key cmd, for example args set to {"cmd": "git grep -n \"def main\" -- '*.py' | head -20"}.

The command runs with bash in the repository root, with a 220 second limit. Output is cut at 5000 characters. A non-zero exit code and stderr are printed after the output.

Lines starting with SUPERVISOR come from the supervisor, which counts your calls. Follow them: when it says reading is closed, change a source file with edit-lines first, and every command works again afterwards.
