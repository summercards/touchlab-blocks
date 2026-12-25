"""Test UI operators against the saved demo. Does not save any changes."""
from pathlib import Path
import bpy,importlib.util,sys,numpy as np,json
root=Path(__file__).resolve().parents[1];file=root/'touchlab_contact.py'
spec=importlib.util.spec_from_file_location('touchlab_contact',file);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
s=bpy.context.scene;o=s.objects;rig=o[m.RIG];pad=o[m.SOFT];water=o[m.WATER];src=o[m.INPUT]
frames=[1,36,52,67,130,156,161,180,186,203,236,244,250,253,256,260,263,270,273,276,279,284,289,293,304,312]

def sample():
    a=[]; b=[]; c=[];d=[]
    for f in frames:
        s.frame_set(f);dg=bpy.context.evaluated_depsgraph_get()
        a.append([list(rig.matrix_world@rig.pose.bones[m.bone(i,2)].tail) for i in range(5)])
        b.append((m.mesh_points(pad.data)[:,2]-m.mesh_points(pad.evaluated_get(dg).data)[:,2]).max())
        c.append(np.abs(m.mesh_points(water.data)[:,2]-m.mesh_points(water.evaluated_get(dg).data)[:,2]).max())
        d.append(list(src.location))
    return [np.array(q) for q in (a,b,c,d)]

def anim_counts():return [len(bpy.data.actions),len(o[m.SOFT].data.shape_keys.key_blocks),len(o[m.WATER].data.shape_keys.key_blocks)]

a,b,c,d=sample();cnt=anim_counts();m.register()
assert bpy.ops.touchlab.goto(frame=156)=={'FINISHED'} and s.frame_current==156
assert bpy.ops.touchlab.select_input()=={'FINISHED'} and bpy.context.view_layer.objects.active==src
before=[rig[k] for k in ('softness','viscosity','waves')]
rig['viscosity']=0.;rig['softness']=0.;rig['waves']=0.
assert bpy.ops.touchlab.solve()=={'FINISHED'}
a1,b1,c1,d1=sample();dist=np.linalg.norm(a1-a,axis=2)
print('zeroed',b1.max(),c1.max(),dist.max(),dist[:10].max(),flush=True)
assert b1.max()<.01 and c1.max()<.01 and dist[10:,:4].max()>3. and dist[:4].max()<.0001
assert np.array_equal(d,d1)
for k,v in zip(('softness','viscosity','waves'),before):rig[k]=v
assert bpy.ops.touchlab.solve()=={'FINISHED'}
a2,b2,c2,d2=sample();delta=[float(np.abs(x-y).max()) for x,y in zip((a,b,c,d),(a2,b2,c2,d2))]
print('restore errors',delta,'count',cnt,anim_counts(),flush=True)
assert max(delta)<.001 and cnt==anim_counts()
assert b[5]>8. and b[-1]==0. and c[16]>0.
assert bpy.ops.touchlab.solve()=={'FINISHED'}
a3,b3,c3,d3=sample();err=max(float(np.abs(x-y).max()) for x,y in zip((a,b,c,d),(a3,b3,c3,d3)))
assert err<.001 and cnt==anim_counts()
report={'compare_frames':frames,'water_max_difference_mm':round(float(dist[10:,:4].max()),4),'drag_x_deltas_mm':np.round(a1[10:,:,0]-a[10:,:,0],3).tolist(),'depth_zero':float(b1.max()),'waves_zero':float(c1.max()),'restoration_errors_mm':delta,'rebake_error_mm':err,'action_and_key_counts':cnt,'source_unchanged':bool(np.array_equal(d,d3))}
print('PASS',report,flush=True)
(root/'review'/'addon_test.json').write_text(json.dumps(report,indent=2))
m.unregister()
