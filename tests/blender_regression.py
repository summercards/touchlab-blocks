"""Blender-only integration tests. Use a disposable background process.

blender -b --factory-startup --disable-autoexec --python-exit-code 9 \
    --python tests/blender_regression.py -- --full --render
"""
import importlib.util
import math
from pathlib import Path
import sys
import tempfile

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Use a fresh Blender background process without opening a project")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "deliverables_1_9_v19"
HAND = ROOT / "hand" / "TouchLab_Fixed.blend"
BOWL = PACKAGE / "Bowl.blend"
context = bpy.context


def enable(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    mod.register()
    return mod


def load(path, plugin):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    source = Path(plugin.__file__)
    embedded = bpy.data.texts[source.name]
    assert embedded.as_string().strip() == source.read_text(encoding="utf8").strip()
    assert not embedded.use_module
    return context.scene


def step(scene, frame):
    scene.frame_set(frame)
    context.view_layer.update()
    context.view_layer.update()
    assert not hand._error and not flow._errors, (hand._error, flow._errors)


def op(code):
    result = bpy.ops.flowball.action(code=code)
    assert result == {"FINISHED"}, (code, result, flow._errors)


def liquid(scene):
    state = flow.tick(scene)
    assert state and state.frame == scene.frame_current and not flow._errors
    quantities = [state.h, state.wrap, state.held, state.bas_h]
    if state.pour_active:
        quantities.append(state.pour_h)
    assert all(np.isfinite(a).all() and a.min() >= -1e-6 for a in quantities)
    volume = (state.h.sum() + state.wrap.sum() + state.held.sum() + state.basin
              + state.jet.volume + state.out + getattr(state, "pour_total", 0.))
    assert abs(volume - state.total) < .001, (state.frame, volume, state.total)
    return state


def points(obj):
    co = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", co.ravel())
    assert np.isfinite(co).all()
    return co


def check_hand():
    original = context.scene
    assert not bpy.ops.touchlab_fixed.home.poll()
    assert not bpy.ops.touchlab_fixed.key.poll()
    assert not bpy.ops.flowball.action.poll()
    assert bpy.ops.touchlab_fixed.create() == {"FINISHED"}
    scene = context.scene
    assert scene != original
    for station in range(4):
        assert bpy.ops.touchlab_fixed.home(station=station) == {"FINISHED"}
        context.view_layer.update()
        assert hand._live.station == station
    o = hand.objects(scene)
    skin = o[hand.SKIN]
    o[hand.WATER].name = "Water (renamed)"
    skin.name = "Wrist (renamed)"
    del skin["curl"]
    skin.location.x += 2
    skin.update_tag()
    step(scene, 2)
    assert "curl" in skin and not hand._error
    assert bpy.ops.scene.new(type="FULL_COPY") == {"FINISHED"}
    clone = context.scene
    step(clone, 3)
    assert hand.objects(clone)[hand.SKIN] != skin
    assert hand._live.ptr == clone.as_pointer()
    assert not flow._states
    print("PASS Fixed create, stations, rename, property recovery, copy", flush=True)


def check_vessel():
    assert bpy.ops.flowball.create(bowl=True) == {"FINISHED"}
    s = context.scene
    s["flow_live"] = False
    obj = flow.roles(s)
    wrist, bowl = obj["wrist"], obj["bowl"]
    wrist.location = (0, -117, 350)
    wrist.update_tag()
    for style in range(6):
        bowl.location = (0, 0, 0)
        bowl.rotation_euler = (0, 0, 0)
        step(s, 1)
        op(str(style))
        op("reset")
        v = liquid(s)
        start = v.h.copy()
        assert abs(start.sum() - 600000.) < .001
        for frame in range(2, 145):
            step(s, frame)
            v = liquid(s)
            assert v.out == 0. and v.jet.volume == 0.
        np.testing.assert_allclose(v.h, start, atol=1e-7, rtol=0.)
        bowl.location = (120., -40., 10.)
        step(s, 145)
        m = np.array(obj["film"].matrix_world)
        center = m[:3, :3] @ points(obj["film"]).mean(0) + m[:3, 3]
        # The bowl follows its transform exactly. Moving water can lag.
        np.testing.assert_allclose(m[:3, 3], [120., -40., 10.], atol=1e-4)
        assert np.linalg.norm(center[:2]-[120.,-40.]) < 10.
        moved = liquid(s)
        assert np.linalg.norm(moved.slosh) > 0. and np.max(abs(moved.h-start)) > .1
        bowl.rotation_euler.y = math.radians(-40.)
        for frame in range(146, 157):
            step(s, frame)
        remaining = liquid(s).h.sum()
        assert 0 < remaining < 598000.
        bowl.rotation_euler.y = 0.
        for frame in range(157, 169):
            step(s, frame)
        assert abs(liquid(s).h.sum() - remaining) < .001
        op("clear")
        assert liquid(s).total == 0. and not len(obj["film"].data.vertices)
        op("reset")
        assert abs(liquid(s).total - 600000.) < .001
    # Record both the hand and the vessel. Only controller inputs get curves.
    step(s, 1)
    for frame, cup, tilt in [(1, .15, 0.), (5, .95, -55.)]:
        step(s, frame)
        wrist["cup"] = wrist["force"] = cup
        bowl.rotation_euler.y = math.radians(tilt)
        wrist.update_tag()
        op("record")
    step(s, 1)
    np.testing.assert_allclose([wrist["cup"], wrist["force"], bowl.rotation_euler.y],
                               [.15, .15, 0.], atol=1e-6)
    assert not obj["rig"].animation_data
    for _ in range(3):
        bpy.ops.flowball.create()
        unused = context.scene
        context.window.scene = s
        bpy.data.scenes.remove(unused)
    step(s, 2)
    assert set(flow._states) <= {x.as_pointer() for x in bpy.data.scenes if x.get("ballflow_ready")}
    print("PASS 6 x 144 static frames, transforms, refill, keys, cache lifecycle", flush=True)


def check_manual():
    bpy.ops.flowball.create()
    s = context.scene
    op("clock")
    assert not flow.realtime(s)
    for f, code in [(1, "stop"), (2, "on"), (18, "on"), (19, "stop"), (28, "stop")]:
        step(s, f)
        op(code)
        op("record")
    step(s, 1)
    op("reset")
    expected_ml = 0.
    for f in range(2, 29):
        step(s, f)
        tube = flow.roles(s)["tube"]
        expected_ml += tube["rate"] * tube["pressure"] * s.render.fps_base / s.render.fps
    v = liquid(s)
    before = v.h.copy()
    assert expected_ml > 0 and abs(v.total/1000.-expected_ml)<1.e-6, (expected_ml,v.total)
    with tempfile.TemporaryDirectory() as td:
        filename = str(Path(td) / "record.blend")
        bpy.ops.wm.save_as_mainfile(filepath=filename, copy=True, relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=filename, load_ui=False, use_scripts=False)
        s = context.scene
        assert flow._SNAPSHOT in s
        np.testing.assert_array_equal(liquid(s).h, before)
    flow.unregister()
    flow.register()
    np.testing.assert_array_equal(liquid(s).h, before)
    step(s, 1)
    step(s, 28)
    np.testing.assert_allclose(liquid(s).h, before, atol=1e-5)
    op("rebuild")
    np.testing.assert_allclose(liquid(s).h, before, atol=1e-5)
    for name, index, frame, grip in (("poke", 1, 69, 0.), ("pat", 4, 65, 0.), ("rub", 2, 82, 1.)):
        context.window.scene = s
        op(name)
        test = context.scene
        assert test["flow_solo"] == index and test["flow_prewet"]
        o = flow.roles(test)
        step(test, frame)
        assert not o["tube"]["pressure"] and abs(o["wrist"]["grip"] - grip) < 1e-5
        assert o["wrist"].location.z < 170 and liquid(test).total > 0.
    print("PASS manual save/load, toggle, seek, replay, poke/pat/rub", flush=True)


def select_vessel(kind):
    scene = next(s for s in bpy.data.scenes if s.get("flow_bowl_kind") == kind)
    context.window.scene = scene
    step(scene, 1)
    flow.reset(scene)
    return scene


def check_pour():
    load(BOWL, flow)
    s = select_vessel(2)
    results = []
    for gravity in (0., .001, 9.81):
        s["flow_gravity"] = gravity
        s.update_tag()
        step(s, 1)
        flow.reset(s)
        for f in range(2, 61):
            step(s, f)
        results.append(liquid(s).pour_out)
    assert 0. == results[0] < results[1] < results[2], results
    for f in range(61, 91):
        step(s, f)
    saved = liquid(s).pour_h.copy()
    step(s, 1)
    step(s, 90)
    np.testing.assert_allclose(liquid(s).pour_h, saved, atol=1e-5)
    print("PASS pour gravity, 1 to 90 jump", flush=True)


def tree(ob, dg):
    ev = ob.evaluated_get(dg)
    me = ev.data
    me.calc_loop_triangles()
    triangles = np.empty((len(me.loop_triangles), 3), "i")
    me.loop_triangles.foreach_get("vertices", triangles.ravel())
    m = np.array(ev.matrix_world)
    xyz = points(ev) @ m[:3, :3].T + m[:3, 3]
    return BVHTree.FromPolygons(xyz.tolist(), triangles.tolist(), all_triangles=True)


def check_full():
    s = load(HAND, hand)
    solids = 0
    for f in range(1, 721):
        step(s, f)
        assert not flow._states and hand._live.sig[0] == f
        o = hand.objects(s)
        target = hand.NAMES[hand._live.station]
        dg = context.evaluated_depsgraph_get()
        if target != hand.WATER:
            assert not tree(o[hand.SKIN], dg).overlap(tree(o[target], dg)), f
            solids += 1
        else:
            points(o[hand.SKIN].evaluated_get(dg))
    assert solids == 480
    print("PASS Fixed 720 frames, 480 solid BVH checks", flush=True)
    load(BOWL, flow)
    for k in range(3):
        s = select_vessel(k)
        for f in range(1, 865):
            step(s, f)
            v = liquid(s)
            assert not hand._live and v.style == (f - 1) // 144
            if f % 12 == 1:
                for role in ("hand", "film", "bowlwater", "palmwater"):
                    if role in v.o:
                        points(v.o[role])
        print("PASS Flow scenario", k, "864 frames", flush=True)


def check_render(module, starts):
    if module is hand:
        s = load(HAND, hand)
        data = list(hand.objects(s).values())
    else:
        load(BOWL, flow)
        s = select_vessel(1)
        roles = flow.roles(s)
        data = [roles[k] for k in ("rig", "hand", "film", "palmwater")]

    def capture(dg):
        for ob in data:
            ev = ob.evaluated_get(dg)
            yield np.array(ev.matrix_world)
            if ev.type == "ARMATURE":
                yield np.array([p.matrix for p in ev.pose.bones])
            elif ev.type == "MESH":
                yield points(ev)

    def collect(scene, dg):
        if dg.mode == "RENDER":
            renders[scene.frame_current] = list(capture(dg))

    frames = [f for start in starts for f in range(start, start+3)]
    references, renders = {}, {}
    for f in range(1, max(frames)+1):
        step(s, f)
        if f in frames:
            references[f] = list(capture(context.evaluated_depsgraph_get()))
    s.render.engine = "BLENDER_WORKBENCH"
    s.render.resolution_x = 96
    s.render.resolution_y = 64
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    bpy.app.handlers.frame_change_post.append(collect)
    try:
        with tempfile.TemporaryDirectory() as td:
            for start in starts:
                step(s, 80 if module is hand else 1)
                s.frame_start, s.frame_end = start, start+2
                s.render.filepath = str(Path(td) / "render_")
                assert bpy.ops.render.render(animation=True) == {"FINISHED"}
    finally:
        bpy.app.handlers.frame_change_post.remove(collect)
    assert sorted(renders) == frames
    for f in frames:
        assert len(references[f]) == len(renders[f])
        for a, b in zip(references[f], renders[f]):
            np.testing.assert_allclose(a, b, atol=.0001, rtol=0., err_msg=f"render frame {f}")
    print("PASS viewport/render", module.__name__, frames, flush=True)


hand = enable(ROOT / "hand" / "touchlab_fixed.py")
flow = enable(ROOT / "touchlab_flow_ball.py")
try:
    assert Path(flow.__file__).read_bytes() == (PACKAGE / "touchlab_flow_ball.py").read_bytes()
    check_hand()
    check_vessel()
    check_manual()
    check_pour()
    if "--full" in sys.argv:
        check_full()
    if "--render" in sys.argv:
        check_render(hand, [260, 395, 585])
        check_render(flow, [50])
finally:
    flow.unregister()
    hand.unregister()
for module in (hand, flow):
    hooks = getattr(module, "_hooks", None) or module.hooks
    assert not any(fn in getattr(bpy.app.handlers, name) for name, fn in hooks)
print("PASS TouchLab plugin regression", flush=True)
