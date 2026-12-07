---
name: locate
description: Finds the functions and classes most likely to need editing for this issue, with file paths and line ranges, in one call. Also lists call sites of a function and where a symbol is defined.
---

# locate

Run the script with `run_skill_script`. Set `skill_name` to the text locate, set `file_path` to the single text value scripts/locate.py (one string, never a list), and put the options in `args` as an object.

Ranked locations for the issue: give `args` one key named query whose value is the issue title followed by any error message, exception name, function names and file paths mentioned in the issue. Example of the args object: query set to the issue text. You may also add k with a number of results (default 8).

Call sites of a function: give `args` one key named callers whose value is the function name, for example render_markdown. This finds plain calls, attribute calls and self./cls. calls, which the code graph tools miss.

Where a symbol is defined: give `args` one key named symbol whose value is the class or function name.

Each result line shows `path:start-end`, the kind (def, async def, class or module), the qualified name and the first line of the definition. Read the top one or two results with `read_file` using those line numbers, then edit. If nothing relevant comes back, search the issue's most specific string with `git grep -n`.
