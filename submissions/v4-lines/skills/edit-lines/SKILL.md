---
name: edit-lines
description: Replaces a range of lines in a file by line number, with no old_string to copy. Use it when edit_file fails. Without text it shows the lines with their numbers.
---

# edit-lines

Run the script with `run_skill_script`. Set `skill_name` to the text edit-lines, set `file_path` to the single text value scripts/edit_lines.py (one string, never a list), and put the options in `args` as an object.

To replace lines: give `args` the keys file (the path, for example pkg/module.py), start and end (the first and last line numbers to replace, inclusive) and text (the complete new code for those lines, with its indentation). Use an empty text to delete the lines; use end equal to start minus 1 to insert before line start.

To see exact line numbers first: give only file, start and end. It prints those lines numbered and changes nothing.

It refuses an edit that would stop a Python file from compiling and shows where. After an edit it prints the changed region with line numbers; check it, then run verify.
