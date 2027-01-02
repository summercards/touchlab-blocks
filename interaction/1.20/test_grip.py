from pathlib import Path
import sys
import json
import zipfile

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


root = Path(__file__).resolve().parent
release = root.parents[2] / 'Releases' / 'TouchLab-Clay-1.20'
release.mkdir(exist_ok=True)
archive = root / 'touchlab_tissue.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as package:
    for file in sorted((root/'touchlab_tissue').iterdir()):
        if file.suffix in {'.py', '.npz'}:
            package.write(file, file.relative_to(root).as_posix())
with zipfile.ZipFile(archive) as package:
    assert package.testzip() is None
sys.path.insert(0, str(archive))
import touchlab_tissue as addon
addon.register()
assert addon.bl_info['version'] == (1, 20, 0)
clay = addon.clay_cycle
report = {}
previous = bpy.context.scene
assert bpy.ops.tlt.grip_lab() == {'FINISHED'}
scene = bpy.context.scene
bpy.data.scenes.remove(previous)
roles = clay.objects(scene)
live = clay._caches[scene.as_pointer()]
scene.render.resolution_percentage = 100
scene.render.use_lock_interface = True
bpy.context.preferences.filepaths.save_version = 0
for area in bpy.context.screen.areas:
    if area.type == 'VIEW_3D':
        space = area.spaces.active
        space.overlay.show_overlays = False
        space.shading.show_cavity = True
        space.shading.cavity_type = 'WORLD'
        space.region_3d.view_camera_zoom = 10
scene.display.matcap_ssao_distance = 6.


def set_inputs(**values):
    for key, value in values.items():
        scene['clay_'+key] = value
    scene.update_tag()
    bpy.context.view_layer.update()


def samples(evaluated=False):
    group = []
    for key in ('hand','slime'):
        obj = roles[key]
        if evaluated:
            obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        group.append(addon.flow.getpts(obj.data) + np.array(obj.location))
    return group


def compare(reference, current):
    return max(float(np.linalg.norm(start-end, axis=1).max()) for start,end in zip(reference, current))


def tree(data, triangles):
    return BVHTree.FromPolygons(data.tolist(), triangles.tolist(), all_triangles=True)


def volume(data):
    return clay.soft.volume_only(data-data.mean(axis=0), live.grid[-1])


set_inputs(finger_force=.75)
bpy.ops.wm.save_as_mainfile(filepath=str(release/'Grip.blend'), compress=True)
assert bpy.ops.tlt.grip_material(rigid=True) == {'FINISHED'}
assert scene['clay_rigid']
reference = samples()
hard_tree = tree(reference[1], live.grid[-1])
hard_volume = volume(reference[1])
distances = clay._signed_clearance(reference[0], hard_tree)
gaps = [float(distances[part[9]].min()) for part in live.top.parts]
assert all(0. <= gap < .3 for gap in gaps)
for force in (0., .25, .5, .75, 1., .5, 0.):
    for mass in (.1, .5, 2.):
        set_inputs(finger_force=force, mass_kg=mass)
        assert compare(reference, samples()) == 0.
set_inputs(grip_demo=True, finger_force=1., mass_kg=.5)
tested = set()
for frame in range(1, 181):
    scene.frame_set(frame)
    hand, body = samples()
    assert np.array_equal(body, reference[1])
    if 31 <= frame <= 158:
        assert np.array_equal(reference[0], hand)
    wrap = live.stats['wrap']
    if wrap not in tested:
        assert not tree(hand, live.top.faces).overlap(hard_tree), frame
        tested.add(wrap)
report['rigid'] = dict(gripFrames=[31,158], maxChangeMM=0., intersections=0, poses=len(tested), fingerGapsMM=gaps)
print('Hard grip OK', report['rigid'], flush=True)
assert bpy.ops.tlt.grip_material(rigid=False) == {'FINISHED'}
set_inputs(grip_demo=False)
measurements = []
sag = []
for mass in (.1, .5, 1., 2.):
    rows = []
    for force in (0., .25, .5, .75, 1., .75, .5, .25, 0.):
        set_inputs(finger_force=force, mass_kg=mass)
        current = samples()
        if not rows:
            relaxed = current
        ratio = volume(current[1])/hard_volume
        assert abs(1.-ratio) < .01
        rows.append([force, live.stats['dent'], live.stats['sag'], ratio])
    assert compare(relaxed, current) == 0.
    assert np.all(np.diff(np.array(rows)[:5,1]) > 0.)
    assert np.all(np.diff(np.array(rows)[4:,1]) < 0.)
    measurements.append(dict(kg=mass, samples=rows))
    sag.append(live.stats['sag'])
assert np.all(np.diff(sag) > 0.)
report['soft'] = measurements
report['softColumns'] = ['grip', 'indentationMM', 'sagMM', 'volumeRatio']
set_inputs(finger_force=1., mass_kg=.5)
full = samples()
live.top.coll.rebuild(full[0])
report['maxSurfaceOverlapMM'] = -float(clay._signed_clearance(full[1],live.top.coll.tree).min())
assert .5 < report['maxSurfaceOverlapMM'] < 1.5
for index, digit in enumerate(clay.grip.DIGITS):
    set_inputs(**{'force_'+digit:0.})
    changed = samples()
    assert np.max(np.abs(changed[1] - full[1])) > 3.
    for other,part in enumerate(live.top.parts):
        moved = not np.array_equal(changed[0][part[9]], full[0][part[9]])
        assert moved == (other == index)
    set_inputs(**{'force_'+digit:1.})
assert compare(full, samples()) == 0.
report['isolatedDigits'] = 5
assert bpy.ops.tlt.strawberry() == {'FINISHED'}
assert bpy.ops.tlt.clay_material() == {'FINISHED'}
print('Soft grip OK', measurements[1], flush=True)

set_inputs(grip_demo=True)
keyframes = (1, 31, 66, 94, 127, 158, 180)
snapshots = {}
for frame in keyframes:
    scene.frame_set(frame)
    snapshots[frame] = samples()
scene.frame_set(66)
assert compare(snapshots[66], samples()) == 0.
assert bpy.ops.tlt.clay_bake() == {'FINISHED'}
assert len(roles['slime'].data.shape_keys.key_blocks) == 180
bpy.ops.wm.save_as_mainfile(filepath=str(release/'Grip-Baked.blend'), compress=True)
addon.unregister()
assert clay.changed not in bpy.app.handlers.frame_change_post
bpy.ops.wm.open_mainfile(filepath=str(release/'Grip-Baked.blend'))
scene = bpy.context.scene
roles = clay.objects(scene)
errors = []
for frame in keyframes:
    scene.frame_set(frame)
    errors.append(compare(snapshots[frame], samples(True)))
assert max(errors)<.001, errors
report['baked'] = dict(frames=180, samples=keyframes, errorMM=max(errors))
addon.register()
assert bpy.ops.tlt.clay_bake() == {'FINISHED'}
assert not roles['hand'].data.shape_keys
bpy.ops.wm.open_mainfile(filepath=str(release/'Grip.blend'))
scene = bpy.context.scene
roles = clay.objects(scene)
set_inputs(finger_force=1.)
assert compare(full, samples()) == 0.
addon.unregister()
(root/'checks.json').write_text(json.dumps(report, indent=2), encoding='utf8')
print('PASS', report['baked'], flush=True)
