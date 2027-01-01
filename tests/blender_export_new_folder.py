"""Blender test: export into a folder that does not exist yet and cannot be created.

Run inside Blender:
  blender -b --factory-startup --python-exit-code 1 -P tests/blender_export_new_folder.py

The parent of the chosen folder gets mode 0500. The scene, the child process and the
file checks are those of blender_export_no_permission.py. Do not run as root.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The other test runs its checks when imported, so only its definitions are executed here.
# __file__ stays this script, so export() starts this one as the child.
_helpers = Path(__file__).with_name("blender_export_no_permission.py")
_source = _helpers.read_text(encoding="utf-8").split('\nif "--" in sys.argv:')[0]
# There the child's result file lies next to the folder, which here may be locked.
_state = 'folder.parent / (folder.name + ".json")'
assert _state in _source
exec(compile(_source.replace(_state, 'STATE / (folder.name + ".json")'), str(_helpers), "exec"), globals())


def run_new_folder():
    global STATE
    tmp = Path(tempfile.mkdtemp(prefix="at_newdir_"))
    locked = [tmp / name for name in ("locked", "locked_deep", "locked_pl")]
    try:
        STATE = tmp / "state"
        STATE.mkdir()
        for parent in locked:
            parent.mkdir()
            parent.chmod(0o500)
        new = locked[0] / "nowy_folder"
        deep = locked[1] / "poziom" / "gleboki_folder"
        polish = locked[2] / "folder_po_polsku"
        control = tmp / "plain" / "poziom" / "kontrola"
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(export, folder, PROPS, language=language) for folder, language in
                    ((new, None), (deep, None), (polish, "pl_PL"), (control, None))]
            new_info, deep_info, pl_info, control_info = [job.result() for job in jobs]

        for label, folder, parent, info in (("new folder", new, locked[0], new_info),
                                            ("two levels deep", deep, locked[1], deep_info)):
            text, said = info["text"], info["text"].lower()
            detail = "%d reports: %r" % (len(info["reports"]), text[:400])
            check(len(info["reports"]) == 1, "1a %s: exactly one report" % label, detail)
            check("cannot write" in said or "cannot create" in said,
                  "1b %s: says it cannot write or create" % label, detail)
            check("another folder" in said, "1c %s: advises another folder" % label, detail)
            check(text and "disk may be full" not in said, "1d %s: does not blame a full disk" % label, detail)
            check(folder.name in text, "1e %s: names the chosen folder" % label, detail)
            check(info.get("result") == ["CANCELLED"], "2 %s: operator returns CANCELLED" % label,
                  "result: %s" % info.get("result"))
            check(os.listdir(parent) == [], "3a %s: nothing is created" % label, str(os.listdir(parent)))
            check("after" in info and info["before"] == info["after"], "3b %s: scene and selection as before" % label,
                  "%s -> %s" % (info.get("before"), info.get("after")))

        said = pl_info["text"].lower()
        detail = repr(pl_info["text"][:400])
        check(len(pl_info["reports"]) == 1, "5a Polish: exactly one report", detail)
        check("inny folder" in said and "another folder" not in said, "5b Polish: advises another folder", detail)
        check(said and "dysk może być pełny" not in said and "disk may be full" not in said,
              "5c Polish: does not blame a full disk", detail)
        check(pl_info.get("result") == ["CANCELLED"], "5d Polish: operator returns CANCELLED",
              "result: %s" % pl_info.get("result"))

        for prop in PROPS:
            why = incomplete(prop, control / ("shot" + SUFFIX[prop]))
            check(not why, "6a ordinary new folder: %s written and complete" % prop, why)
        check(control_info.get("result") == ["FINISHED"], "6b ordinary new folder: FINISHED",
              "result: %s, %s" % (control_info.get("result"), control_info["text"][:400]))
    finally:
        for parent in locked:
            if parent.is_dir():
                parent.chmod(0o700)
        shutil.rmtree(tmp, ignore_errors=True)


if "--" in sys.argv:
    child(json.loads(sys.argv[sys.argv.index("--") + 1]))
    sys.exit(0)

run_new_folder()
print("\n%d checks failed" % len(FAILURES))
for name in FAILURES:
    print("  FAIL", name)
if FAILURES:
    sys.exit(1)
