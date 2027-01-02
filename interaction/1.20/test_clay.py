import bpy
import numpy as np
import json
import sys
from pathlib import Path


root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as addon
addon.register()
clay=addon.clay_cycle
bpy.ops.wm.open_mainfile(filepath=str(root.parent/'1.19'/'Knead.blend'))
scene=bpy.context.scene
roles=clay.objects(scene)
assert scene.get('tl_clay_mode')=='inverted'
scene.frame_set(1)
assert scene['clay_mass_kg']==.5
heights=[]
for mass in (.1,.5,2.):
    scene['clay_mass_kg']=mass
    scene.update_tag()
    scene.frame_set(1)
    data=addon.flow.getpts(roles['slime'].data)
    live=clay._caches[scene.as_pointer()]
    assert np.all(data[live.top.pins2,2]==380.)
    heights.append(float(data[:,2].min()))
assert np.all(np.diff(heights)<0.)
print('Knead 1.19',heights,flush=True)
scene['clay_manual']=True
grips=[]
for force in (.0,.5,.96,.0):
    scene['clay_manual_grip']=force
    scene.update_tag()
    bpy.context.view_layer.update()
    data=addon.flow.getpts(roles['slime'].data)
    live.top.coll.rebuild(addon.flow.getpts(roles['hand'].data)+np.array(roles['hand'].location))
    grips.append(float(clay._signed_clearance(data,live.top.coll.tree).min()))
assert grips[0]>grips[1]>grips[2] and grips[3]==grips[0]
print('Manual',grips,flush=True)
bpy.ops.tlt.clay_cycle()
scene=bpy.context.scene
roles=clay.objects(scene)
scene.frame_set(370)
assert np.all(np.isfinite(addon.flow.getpts(roles['hand'].data)))
scene.frame_set(449)
data=addon.flow.getpts(roles['slime'].data)
assert np.all(np.isfinite(data))
print('Palm',data.min(0),flush=True)
scene.frame_set(750)
data=addon.flow.getpts(roles['slime'].data)
live=clay._caches[scene.as_pointer()]
assert np.all(data[live.top.pins2,2]==380.)
assert len(data)==10242
addon.unregister()
(root/'clay_checks.json').write_text(json.dumps(dict(invertedMinZMM=heights,gripDistanceMM=grips,cycle=[370,449,750]),indent=2))
print('PASS')
