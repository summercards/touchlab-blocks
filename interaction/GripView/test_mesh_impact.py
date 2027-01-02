"""Run in Blender with --factory-startup -b --python-exit-code 1 -P test_mesh_impact.py."""
from pathlib import Path
import sys
import bpy
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root/'touchlab_tissue.zip' if '--zip' in sys.argv else root))
from touchlab_tissue import mesh_impact as mi

bpy.ops.wm.read_factory_settings(use_empty=True)
mi.hooks(True)
assert not bpy.ops.tlt.mesh_impact.poll()
s = bpy.context.scene
s.unit_settings.scale_length = .001
s.render.fps = 60
s.frame_set(8)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=128, location=(2, 3, 4))
src = bpy.context.active_object
src.scale.xy = (1.2, .85)
src.rotation_euler.z = .42
base = np.array([v.co[:] for v in src.data.vertices])
edge = np.flatnonzero(np.max(abs(base), axis=1) > 63.).tolist()
fixed = src.vertex_groups.new(name='边缘')
fixed.add(edge, 1., 'REPLACE')
rigid = src.vertex_groups.new(name='硬层')
rigid.add(list(range(len(base))), 1., 'REPLACE')
def run(**changes):
    old = set(bpy.data.objects)
    assert bpy.ops.tlt.mesh_impact(pin_group=fixed.name, frames=72, **changes) == {'FINISHED'}
    obj, = set(bpy.data.objects)-old
    assert not src.data.shape_keys and s.frame_current == 8
    assert obj['tl_impact_pinned'] == len(edge)
    samples = np.array([[v.co[:] for v in k.data] for k in obj.data.shape_keys.key_blocks])
    assert np.max(abs(samples[0]-base)) < 1.e-5
    assert np.max(abs(samples[:, edge]-base[edge])) < 1.e-5
    return obj, samples-base

obj, displacement = run()
hit = obj['tl_impact_vertex']
assert displacement[:, hit, 2].min() < -1.
assert displacement[:, hit, 2].max() > .01
assert np.max(abs(displacement[-1])) < .015
assert np.max(abs(displacement[:, :, :2])) < 1.e-6
stiff, rigid_displacement = run(hard_group=rigid.name)
assert np.max(abs(rigid_displacement)) < np.max(abs(displacement))
_, floor = run(gravity=9.81, floor=True)
assert abs(floor.min()+4.) < 1.e-4
_, control = run(speed=0.)
assert np.max(abs(control)) < 1.e-6
_, horizontal = run(direction=(1., 0., 0.), cursor=True)
assert np.max(abs(horizontal[:, :, 2])) < 1.e-6
assert np.max(abs(horizontal[:, :, :2])) > 1.
near = np.argmin(np.linalg.norm(base-[25.6, 0., 0.], axis=1))
assert np.argmin(displacement[:, near, 2]) > np.argmin(displacement[:, hit, 2])
s.frame_set(11)
eval_obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
assert abs(eval_obj.data.vertices[hit].co.z-displacement[3,hit,2]) < 1.e-4
mi.hooks(False)
s.frame_set(8)
assert abs(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices[hit].co.z)<1.e-4
print('PASS', dict(peak_mm=obj['tl_impact_peak_mm'],stiff_mm=stiff['tl_impact_peak_mm'],
                   floor_z_mm=floor.min()+4., center_peak_frame=np.argmin(displacement[:, hit, 2])+8,
                   neighbor_peak_frame=np.argmin(displacement[:, near, 2])+8))

