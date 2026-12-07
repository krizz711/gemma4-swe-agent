---
name: context
description: Everything about one function or class in one call - its whole definition with line numbers, the repository functions it calls, where it is called, and the tests that use it. Use it instead of reading files piece by piece.
---

# context

Run the script with run_skill_script. Set skill_name to the text context, set file_path to the single text value scripts/context.py (one string, never a list, nothing after the .py), and put the options in args as an object.

Give `args` the key symbol: a function or class name (parse_header), a method (Console.print) or a dotted path (rich.console.Console.print). Add the key file (for example pkg/module.py) only when the same name is defined in several files.

It prints the definition with the exact line numbers edit-lines needs, the repository functions it calls with their line ranges, every call site in the source, and the test lines that call it. Call it again on any function it lists to follow the code.
