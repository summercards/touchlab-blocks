"""Run with the system Python: python tests/gui_regression.py /path/to/blender.

The parent prepares a disposable profile. Only the child runs inside Blender.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TAG = "TOUCHLAB_UI_PROFILE"


def launcher():
    blender = sys.argv[1] if len(sys.argv) > 1 else "blender"
    with tempfile.TemporaryDirectory(prefix="touchlab-ui-") as base:
        profile = Path(base)
        env = dict(os.environ, BLENDER_USER_RESOURCES=base, TEMP=base, TMP=base,
                   TMPDIR=base, PYTHONDONTWRITEBYTECODE="1")
        env[TAG] = base
        for item in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
            folder = profile / item.lower()
            folder.mkdir()
            env["BLENDER_USER_" + item] = str(folder)
        command = [blender, "--factory-startup", "--disable-autoexec", "-t", "6",
                   "-p", "0", "0", "940", "720", "--python-exit-code", "9",
                   "--python", str(Path(__file__).resolve())]
        subprocess.run(command, env=env, check=True, timeout=180)
        if not (profile / "passed").is_file():
            raise RuntimeError("Blender GUI test did not reach the last assertion")
    print("PASS isolated add-on install, coexistence, undo, redo, disable, remove")


def state(module, enabled=True):
    hooks = getattr(module, "_hooks", None) or module.hooks
    timer = getattr(module, "_timer", None) or module._time_step
    classes = getattr(module, "_classes", None) or module.classes
    assert all(cls.is_registered == enabled for cls in classes)
    for event, fn in hooks:
        assert getattr(bpy.app.handlers, event).count(fn) == int(enabled), event
    assert bpy.app.timers.is_registered(timer) == enabled
    assert not module._error, module._error


def refresh():
    bpy.context.view_layer.update()
    bpy.context.view_layer.update()


def undo_pair(name, inspect, edit):
    bpy.ops.ed.undo_push(message="Before " + name)
    before = inspect()
    edit()
    refresh()
    changed = inspect()
    assert before != changed
    bpy.ops.ed.undo_push(message="After " + name)
    assert bpy.ops.ed.undo() == {"FINISHED"}
    refresh()
    assert inspect() == before
    assert bpy.ops.ed.redo() == {"FINISHED"}
    refresh()
    assert inspect() == changed
    print("PASS undo / redo", name, flush=True)


def scenario():
    c = bpy.context
    profile = Path(os.environ[TAG]).resolve()
    c.preferences.view.show_splash = False
    c.preferences.use_preferences_save = False
    yield .25
    addons = Path(bpy.utils.user_resource("SCRIPTS", path="addons", create=True)).resolve()
    assert profile in addons.parents
    assert profile in Path(bpy.utils.user_resource("CONFIG", create=True)).resolve().parents
    assert not bpy.data.filepath
    original = set(c.scene.objects.keys())
    sources = [ROOT / "hand/touchlab_fixed.py", ROOT / "touchlab_flow_ball.py"]
    if (ROOT / "touchlab_blocks.py").exists():
        sources.append(ROOT / "touchlab_blocks.py")
    prefs = bpy.ops.preferences
    for src in sources:
        assert prefs.addon_install(filepath=str(src), overwrite=True) == {"FINISHED"}
        assert prefs.addon_enable(module=src.stem) == {"FINISHED"}
        module = sys.modules[src.stem]
        assert addons in Path(module.__file__).resolve().parents
        state(module)
    yield .3
    assert set(c.scene.objects.keys()) == original
    assert not bpy.ops.touchlab_fixed.key.poll() and not bpy.ops.flowball.action.poll()
    for n in range(3):
        order = sources[n:] + sources[:n]
        for src in order:
            module = sys.modules[src.stem]
            prefs.addon_disable(module=src.stem)
            state(module, False)
        for src in reversed(order):
            prefs.addon_enable(module=src.stem)
            state(sys.modules[src.stem])
        yield .12
    hand, flow = (sys.modules[f.stem] for f in sources[:2])
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "hand/TouchLab_Fixed.blend"),
                            load_ui=False, use_scripts=False)
    c.scene.frame_set(392)
    yield .2

    def move(ob):
        ob.location.z += 10.
        ob.update_tag()

    def wrist():
        return hand.objects(c.scene)[hand.SKIN]

    undo_pair("Fixed wrist", lambda: wrist().location.z, lambda: move(wrist()))
    old_name = c.scene.name
    old_objects = set(c.scene.objects.keys())
    assert bpy.ops.flowball.create(bowl=True) == {"FINISHED"}
    assert set(bpy.data.scenes[old_name].objects.keys()) == old_objects
    yield .2

    def controller():
        return flow.roles(c.scene)["wrist"]

    undo_pair("Flow wrist", lambda: controller().location.z, lambda: move(controller()))
    bpy.ops.flowball.action(code="clock")
    controller().location = (0., -117., 280.)
    flow.roles(c.scene)["bowl"].rotation_euler.y = -.38
    for frame in range(2, 10):
        c.scene.frame_set(frame)
        refresh()

    def signature():
        v = flow.tick(c.scene)
        return v.total, v.out, v.jet.volume, hashlib.sha256(v.h.tobytes()).hexdigest()

    undo_pair("Flow clear", signature, lambda: bpy.ops.flowball.action(code="clear"))
    bpy.ops.flowball.action(code="reset")
    for frame in range(10, 22):
        c.scene.frame_set(frame)
        refresh()
    before = signature()
    assert before[1] > 0 and before[2] > 0
    prefs.addon_disable(module=sources[1].stem)
    assert flow._SNAPSHOT in c.scene
    prefs.addon_enable(module=sources[1].stem)
    flow = sys.modules[sources[1].stem]
    refresh()
    assert signature() == before
    c.window.scene = bpy.data.scenes[old_name]
    refresh()
    yield .2
    for src in sources:
        module = sys.modules[src.stem]
        state(module)
        prefs.addon_disable(module=src.stem)
        state(module, False)
        with c.temp_override(window=c.window, area=c.screen.areas[0]):
            assert prefs.addon_remove(module=src.stem) == {"FINISHED"}
        assert not (addons / src.name).exists()
    (profile / "passed").write_text("ok", encoding="ascii")


if __name__ == "__main__":
    if TAG not in os.environ:
        if "bpy" in sys.modules:
            raise RuntimeError("Run via system Python, not inside a Blender session")
        launcher()
    else:
        import bpy
        import traceback
        steps = scenario()

        def advance():
            try:
                return next(steps)
            except StopIteration:
                pass
            except Exception:
                traceback.print_exc()
            bpy.ops.wm.quit_blender()
            return None

        bpy.app.timers.register(advance, first_interval=.25, persistent=True)
