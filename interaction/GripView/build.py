import json,sys,bpy
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import touchlab_tissue as t
t.register()
from touchlab_tissue import palm, monitor, rupture, cushion as c, flow, fixed
assert '.zip' in t.__file__
empty=bpy.context.scene
s=palm.build(bpy.context)
s.name='01  |  实时握压'
bpy.data.scenes.remove(empty)
s.frame_set(60)
s.camera.data.passepartout_alpha=0.
def display():
    for a in bpy.context.screen.areas:
        if a.type=='VIEW_3D':
            v=a.spaces.active
            v.overlay.show_overlays=False
            v.show_gizmo=False
            v.shading.background_type='WORLD'
            v.shading.show_specular_highlight=False
            v.shading.color_type='VERTEX'
            v.region_3d.view_camera_zoom=4.
            v.region_3d.view_camera_offset=(0.,-.045)
display()
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(root/'GripView-Live.blend'),compress=True,copy=True)
b,rows=rupture.bake(bpy.context)
b.name='02  |  捏爆与喷水'
b.camera.data.passepartout_alpha=0.
assert rows[80]['damage'] and rows[79]['damage']==0
assert abs(rows[-1]['out_ml']-58.57029425)<.0001
b.frame_set(83)
bpy.context.window.scene=s
s.frame_set(60)
display()
bpy.ops.wm.save_as_mainfile(filepath=str(root/'GripView.blend'),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(root/'GripView.blend'))
s,b=bpy.data.scenes
sim=c.solver(flow,fixed)
bpy.context.window.scene=b
maxdiff=0.
for f in [135,81,1,60,75,93,128,100,51,79]:
    b.frame_set(f)
    state=monitor.state(b)
    assert state['frame']==f
    maxdiff=max(maxdiff,abs(state['stats']['pressure']-rows[f-1]['pressure']))
assert maxdiff<1e-6
bpy.context.window.scene=s
roles=palm.objects(s)
def update():
    s.update_tag()
    bpy.context.view_layer.update()
    return monitor.state(s)
def inspect():
    return [flow.getpts(roles[k].data).copy() for k in ('gel','hand')]
result={'version':t.bl_info['version'],'baked_pressure_difference':maxdiff,'inputs':[],'digits':[]}
compare=root.parent/'Grip620'/'reference'/'comparison.npz'
if compare.exists():
    with np.load(compare) as ref:
        errors=[]
        for f in range(1,78):
            s.frame_set(f)
            state=monitor.state(s)
            assert state['frame']==f
            errors.append(float(np.max(np.linalg.norm(flow.getpts(roles['gel'].data)-c.world(ref['reference'][f-1]),axis=1))))
        result['web_max_mm']=max(errors)
        assert max(errors)<.0001
s.frame_set(60)
s['palm620_manual']=True
for force in [0,.25,.5,.75,1]:
    s['palm620_force']=float(force)
    d=update()
    assert np.allclose(d['added'],force)
    mag=np.linalg.norm(np.diff(d['bones'],axis=1),axis=2)
    assert np.allclose(mag,sim.lengths*.78*c.HAND_UNIT*c.MM,atol=.0001)
    result['inputs'].append([force,d['stats']['pressure'],float(d['heat'].mean())])
assert (np.diff(np.array(result['inputs']),axis=0)>0).all()
full=inspect()
for i in range(5):
    s['palm620_d%d'%i]=0.
    u=update()
    assert np.allclose(u['added'],1.-np.eye(5)[i])
    delta=float(np.max(abs(u['heat']-d['heat'])))
    assert delta>.01
    result['digits'].append(delta)
    s['palm620_d%d'%i]=1.
    update()
for key in ('surface','heat','skin','bones','legend','enabled'):
    setattr(s.tl_inspect,key,not getattr(s.tl_inspect,key))
    update()
    assert all(np.array_equal(x,y) for x,y in zip(full,inspect()))
s.frame_set(23)
s.frame_set(60)
assert np.array_equal(monitor.state(s)['heat'],d['heat'])
t.unregister()
assert not hasattr(bpy.types.Scene,'tl_inspect') and not monitor._handles
t.register()
t.unregister()
print('PASS',result)
(root/'validation.json').write_text(json.dumps(result,indent=2))

