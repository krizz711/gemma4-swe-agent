---
name: edit-lines
description: The only way to change source files. Replaces a range of lines by line number (nothing has to be copied), shows numbered lines, or creates a new source file. Refuses test files and edits that break compilation.
---

# edit-lines

Run the script with run_skill_script. Set skill_name to the text edit-lines, set file_path to the single text value scripts/edit_lines.py (one string, never a list, nothing after the .py), and put the options in args as an object.

To replace lines: give args the keys file (the path, for example pkg/module.py), start and end (the first and last line numbers to replace, inclusive) and text (the complete new code for those lines, with its indentation). Use end equal to start minus 1 to insert before line start.

To delete lines: give file, start, end and delete true, with no text. Never send an empty text; that call usually arrives broken.

If the reply says skill_name is required although you set it, the call arrived garbled: send it again with file_path exactly scripts/edit_lines.py and no backtick.

To see exact line numbers: give only file, start and end. It prints those lines numbered and changes nothing.

To create a new source file: give file (the new path), start 1, end 0 and text (the whole file).

It refuses test files and any edit that would stop a Python file from compiling, and shows why. After an edit it says whether the file compiles, prints the whole edited function with line numbers, reruns your newest script in /tmp (30 s) and shows the diff of the file, so no separate calls are needed for those checks.
