"""Blender 4.5 -b --factory-startup --disable-autoexec -t 4 --python-exit-code 9 --python tests/water_entry.py

Optional arguments after -- are --plugin candidate.py and --report result.json.
The positional form -- result.json candidate.py [sphere|hand] also works.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError("Run in a separate background Blender session with no project loaded")

parser = argparse.ArgumentParser()
parser.add_argument("--report", type=Path)
parser.add_argument("--plugin", type=Path)
parser.add_argument("paths", nargs="*")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
suite = "all"
for item in args.paths:
    if item in ("sphere", "hand"):
        suite = item
    elif item.lower().endswith(".py") and args.plugin is None:
        args.plugin = Path(item)
    elif item.lower().endswith(".json") and args.report is None:
        args.report = Path(item)
    else:
        parser.error("Unexpected argument " + item)

source = (args.plugin or Path(__file__).resolve().parents[1] / "touchlab_flow_ball.py").resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(source.parent))
spec = importlib.util.spec_from_file_location("touchlab_flow_ball", source)
w = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = w
spec.loader.exec_module(w)

RADIUS = 14.0  # mm
FILL = 470.0  # mL, leave room for displacement without overflow
ctx = bpy.context
out = dict(version=w.bl_info["version"], sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
           blender=bpy.app.version_string, tests={})


def step(scene, frame):
    scene.frame_set(frame)
    ctx.view_layer.update()
    ctx.view_layer.update()
    v = w.tick(scene)
    assert v and not w._errors and v.frame == frame, (w._errors, frame)
    return v


def coords(obj):
    ev = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    xyz = np.empty((len(ev.data.vertices), 3), np.float32)
    ev.data.vertices.foreach_get("co", xyz.ravel())
    matrix = np.asarray(ev.matrix_world)
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def solid_volume(obj, level, pitch):
    """Integrate the union of evaluated solid intervals, independent of solver proxies."""
    mesh = obj.evaluated_get(ctx.evaluated_depsgraph_get()).data
    mesh.calc_loop_triangles()
    vertices = coords(obj)
    tree = BVHTree.FromPolygons(vertices.tolist(), [t.vertices[:] for t in mesh.loop_triangles],
                                all_triangles=True)
    # Manual 190 mm bowl, inner bottom Z=6, sagitta 42 mm.
    radius, height = 95.0, 42.0
    sphere = (radius**2 + height**2) / (2 * height)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    volume = 0.0
    columns = ambiguous = 0
    # Offset both axes to avoid vertices on symmetry planes.
    for x in np.arange(max(-radius, lo[0]) + .37 * pitch, min(radius, hi[0]), pitch):
        for y in np.arange(max(-radius, lo[1]) + .54 * pitch, min(radius, hi[1]), pitch):
            rho = x*x + y*y
            if rho >= radius**2:
                continue
            floor = 6.0 + sphere - math.sqrt(sphere**2 - rho)
            if floor >= level:
                continue
            z, previous = lo[2] - .5, floor
            winding = crossings = 0
            while z <= hi[2]:
                hit, normal, _, _ = tree.ray_cast((x, y, z), (0, 0, 1), hi[2] + 1.0 - z)
                if hit is None:
                    break
                current = max(floor, min(level, hit.z))
                if winding:
                    volume += current - previous
                winding += 1 if normal.z < 0 else -1
                previous, z = current, hit.z + .0003
                crossings += 1
                assert crossings < 120, (x, y, z)
            if crossings:
                columns += 1
                ambiguous += int(winding != 0)
    assert columns and ambiguous / columns < .001, (columns, ambiguous)
    return dict(pitch=pitch, columns=columns, doubt=ambiguous, solid_ml=volume * pitch**2 / 1000.)


def create(kind):
    assert bpy.ops.flowball.create(bowl=True) == {"FINISHED"}
    scene = ctx.scene
    scene["flow_live"] = False
    scene["flow_prefill"] = FILL * 1000
    scene.render.fps, scene.render.fps_base = 24, 1.0
    ctrl = w.roles(scene)["wrist"]
    ctrl.location = (320., 260., 290.)
    ctrl.update_tag()
    if kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=80, ring_count=48, radius=RADIUS,
                                             location=(0., 0., 88.))
        ctrl = ctx.active_object
        assert bpy.ops.flowball.action(code="block") == {"FINISHED"}
        assert scene.get("flow_obstacle") == ctrl
    else:
        ctrl.location = (0., 40., 99.)
        ctrl.rotation_euler = (math.pi, 0., 0.)
        ctrl["open"], ctrl["cup"], ctrl["grip"] = 1., 0., 0.
        ctrl["force"], ctrl["pad_soft"] = .12, .45
    ctx.view_layer.update()
    step(scene, 1)
    w.reset(scene)
    v = step(scene, 1)
    assert abs(v.h.sum() / 1000. - FILL) < 1e-5
    return scene, ctrl, v


def run(kind, n, depth, match=None):
    scene, ctrl, initial = create(kind)
    radius = np.hypot(w.X, w.Y)
    if kind == "sphere":
        far_mask = (radius <= 70.) & (radius >= 44.)
    else:
        far_mask = (abs(w.X) > 54.) & (radius < 76.)
    level = float(np.median((initial.h + initial.base)[far_mask]))
    if kind == "sphere":
        high, low = level + RADIUS + 4., level + RADIUS - depth
    else:
        high, low = 65., 30.
    tag = f"{kind}_n{n}_d{depth}_V{int(FILL)}" + ("_matched" if match else "")
    data = out["tests"][tag] = dict(still=level, rows=[])
    rows = data["rows"]
    stages = [("before", 3, high, high), ("push", n, high, low), ("hold", 36, low, low),
              ("pull", n, low, high), ("still", 36, high, high)]
    for stage, count, start, end in stages:
        for i in range(1, count + 1):
            f = len(rows) + 2
            # For the matched sphere replay the actual lowest point of the deforming hand.
            target = match[f-2]["zmin"] + RADIUS if match else start + (end - start) * i / count
            ctrl.location.z = target
            ctrl.update_tag()
            v = step(scene, f)
            z = ctrl.location.z
            surface = v.base + v.h
            far = float(np.median(surface[far_mask]))
            volume = v.h.sum()
            displaced = (np.maximum(0., far - v.base[v.ok]).sum() - volume) / 1000.
            accounted = (volume + v.wrap.sum() + v.out + v.held.sum() + v.jet.volume
                         + v.basin + getattr(v, "pour_total", 0.))
            error = (accounted - FILL * 1000.) / 1000.
            assert abs(error) < 1e-6 and abs(v.total / 1000. - FILL) < 1e-6, (tag, f, error)
            assert np.isfinite(surface).all() and np.isfinite(v.wave).all(), (tag, f)
            row = dict(f=f, stage=stage, index=i, ctrl_z=z, far=far, disp_ml=displaced,
                       pool_ml=volume/1000., err_ml=error, wave=abs(v.wave).max(),
                       far_std=surface[far_mask].std())
            film = coords(v.o["film"])
            rad = np.hypot(film[:, 0], film[:, 1])
            band = (rad > RADIUS + 5.) & (rad < 42.) if kind == "sphere" else (rad < 82.)
            band &= (film[:, 2] > level - 8.) & (film[:, 2] < level + 16.)
            assert band.any(), (tag, f, "no visible surface")
            row["mesh_q95"] = np.quantile(film[band, 2], .95) - far
            if kind == "sphere":
                dep = max(0., min(2 * RADIUS, far - (z - RADIUS)))
                row["depth"] = dep
                row["analytic_ml"] = math.pi * dep**2 * (RADIUS - dep/3.) / 1000.
                middle = film[rad < 1.1, 2]
                row["centre_mesh_z"] = middle.max() if len(middle) else None
            else:
                row["zmin"] = coords(v.o["hand"])[:, 2].min()
            if stage == "hold" and i == count:
                solid = v.o["hand"] if kind == "hand" else ctrl
                data["geometry"] = [solid_volume(solid, far, pitch) for pitch in (1., .5)]
            rows.append(row)

    hold = [r for r in rows if r["stage"] == "hold"][-1]
    coarse, fine = (g["solid_ml"] for g in data["geometry"])
    reference = hold.get("analytic_ml", fine)
    assert reference > 1. and abs(coarse - fine) < .02 * fine, (tag, coarse, fine)
    assert abs(fine - reference) < .02 * reference, (tag, fine, reference)
    bias = hold["disp_ml"] / reference - 1.
    assert abs(bias) < .03, (tag, "displacement", hold["disp_ml"], reference, bias)
    if kind == "sphere" and depth > 2 * RADIUS and not match:
        assert hold["depth"] == 2 * RADIUS, (tag, "not submerged")
        middle = hold["centre_mesh_z"]
        assert middle is not None and abs(middle - hold["far"]) < .2, (tag, "unclosed", middle, hold["far"])
    moving = [r for r in rows if r["stage"] in ("push", "hold")]
    peak = max(r["wave"] for r in moving)
    remote = max(r["far_std"] for r in moving)
    assert peak > .05 and remote > .005, (tag, "no propagation", peak, remote)
    assert rows[-1]["wave"] < .2 * peak and abs(rows[-1]["disp_ml"]) < 1., (tag, "settling", rows[-1])
    data["metrics"] = dict(bias=bias, peak=peak, remote=remote,
                           crest=max(r["mesh_q95"] for r in moving))
    print("PASS", tag, data["metrics"], flush=True)
    return data


def compare(pair):
    fast, slow = [item["metrics"] for item in pair]
    for field in ("peak", "remote", "crest"):
        assert fast[field] > 1.2 * slow[field] > 0., (field, fast, slow)


def main():
    if suite in ("all", "sphere"):
        for depth in (12, 32):
            compare([run("sphere", n, depth) for n in (6, 24)])
    if suite in ("all", "hand"):
        hands, matched = [], []
        for n in (6, 24):
            hands.append(run("hand", n, 32))
            matched.append(run("sphere", n, 32, match=hands[-1]["rows"]))
        compare(hands)
        compare(matched)
    if args.report:
        args.report.write_text(json.dumps(out, indent=1, allow_nan=False,
                                          default=lambda x: x.item()), encoding="utf8")
    print("PASS water entry", len(out["tests"]), "cases", flush=True)


w.register()
try:
    main()
finally:
    w.unregister()
