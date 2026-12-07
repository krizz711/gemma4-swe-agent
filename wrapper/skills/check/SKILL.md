---
name: check
description: Inspect your patch before submitting - the functions you changed, other definitions and call sites that may need the same change, and the existing tests that import your changed modules (run once). Changes nothing.
---

# check

Call it once after your edit, before submit_patch: run_skill_script with skill_name check and file_path scripts/check.py, and no args.

It prints three short sections:
- DIFF: the files and functions your patch changes, and a warning if you edited a test file (those edits are discarded).
- COMPLETE: other definitions of a changed function elsewhere in the package, call sites that no longer match a changed signature, and new public names not exported. These are hints: change a listed place only if it really needs the same fix.
- REGRESS: the result of the existing tests that import your changed modules. A FAILED assertion means your patch probably broke existing behaviour: fix it. An ERROR (setup or collection) is usually not caused by your change.
