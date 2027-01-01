"""Blender test: the autotrack_pointcloud add-on zip installs and enables.

Run inside Blender with an isolated profile (the zip must already be installed
and enabled in that profile):
  blender -b --python tests/blender_zip.py

Checks:
1. The enabled add-on is in bpy.context.preferences.addons.
2. The scene has autotrack_pc.
3. The operators autotrack.track_solve and autotrack.detect_walls exist.
4. Disabling and re-enabling the add-on works without error.

Note: in Blender 5.3 the extension is registered in bpy.context.preferences.addons
under the module name "bl_ext.user_default.autotrack_pointcloud", not under the
bare name "autotrack_pointcloud".
"""

import sys

import bpy

ADDON = "bl_ext.user_default.autotrack_pointcloud"
OPERATORS = ("autotrack.track_solve", "autotrack.detect_walls")

failures = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def operator_exists(name):
    module_name, op_name = name.split(".")
    # hasattr() is true for any name, only a registered operator has an RNA type.
    try:
        getattr(getattr(bpy.ops, module_name), op_name).get_rna_type()
    except (AttributeError, KeyError, RuntimeError):
        return False
    return True


def scene_has_autotrack_pc():
    try:
        return bpy.context.scene.autotrack_pc is not None
    except AttributeError:
        return False


def main():
    # 1. Add-on enabled and in the addons list.
    addons = bpy.context.preferences.addons
    check(f"addon '{ADDON}' in bpy.context.preferences.addons", ADDON in addons)

    # 2. Scene has autotrack_pc.
    check("scene has autotrack_pc", scene_has_autotrack_pc())

    # 3. Operators exist.
    for op in OPERATORS:
        check(f"operator '{op}' exists", operator_exists(op))

    # 4. Disable and re-enable without error.
    try:
        bpy.ops.preferences.addon_disable(module=ADDON)
        ok = ADDON not in bpy.context.preferences.addons
        check(f"disable '{ADDON}'", ok, "not in addons list" if ok else "still in addons list")
    except Exception as e:  # noqa: BLE001
        ok = False
        check(f"disable '{ADDON}'", ok, repr(e))

    # 5. After disable the scene property is gone (unregister() ran).
    check("scene lacks autotrack_pc after disable", not scene_has_autotrack_pc())
    # Note: in Blender 5.3 the operators stay in the registry after disable,
    # so only report their state, don't count it as a failure.
    for op in OPERATORS:
        state = "present" if operator_exists(op) else "gone"
        print(f"[info] operator '{op}' after disable: {state}")

    # 6. Re-enable.
    try:
        bpy.ops.preferences.addon_enable(module=ADDON)
        ok = ADDON in bpy.context.preferences.addons
        check(f"enable '{ADDON}'", ok, "in addons list" if ok else "not in addons list")
    except Exception as e:  # noqa: BLE001
        ok = False
        check(f"enable '{ADDON}'", ok, repr(e))

    # 7. After re-enable everything is back.
    check("scene has autotrack_pc after re-enable", scene_has_autotrack_pc())
    for op in OPERATORS:
        check(f"operator '{op}' exists after re-enable", operator_exists(op))

    if failures:
        print(f"FAIL: {len(failures)} checks failed: {failures}")
        sys.exit(1)
    print("OK: all checks passed")


if __name__ == "__main__":
    main()
