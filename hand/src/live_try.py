from pathlib import Path
import sys,importlib.util,math,time,json
import bpy,numpy as np
root=Path(__file__).resolve().parents[1];assert bpy.app.background
p=root/'touchlab_live.py';spec=importlib.util.spec_from_file_location('touchlab_live',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
s=bpy.context.scene;o=s.objects;dg=bpy.context.evaluated_depsgraph_get();update=bpy.context.view_layer.update
if not s.get(m.MARK):m.convert(s)
m.register();w=o[m.SKIN];rig=o[m.RIG];soft=o[m.SOFT];water=o[m.WATER];arch=o[m.HARD]

def xyz(ob):
    ob=ob.evaluated_get(dg);M=np.array(ob.matrix_world);return m.mesh_points(ob.data)@M[:3,:3].T+M[:3,3]

def check():
    update();update()
    if m._error:raise RuntimeError(m._error)
    x=m._live
    a=xyz(w);tilt=rig.pose.bones['Index.01.R'].rotation_euler.x
    print('frame',s.frame_current,'solver',x and (x.ticks,round(x.ms,3),x.hits,round(x.lift,2),round(x.dent,2),round(x.drag,2)),'hand',np.round(list(w.location),2),'min_z',round(float(a[:,2].min()),2),'index',round(tilt,4),'pad',round(float(np.max(m.mesh_points(soft.data)[:,2]-xyz(soft)[:,2])),2),'wave',round(float(np.abs(m.mesh_points(water.data)[:,2]-xyz(water)[:,2]).max()),2),flush=True)

w.location.z+=.1;check()
print('animation:',list(bpy.data.actions.keys()),'hidden',rig.hide_get(),'skin rotation',list(w.rotation_euler),'skin parent',w.parent)
for st in (0,1,2):
    print('jump',st,bpy.ops.touchlab_live.home(station=st));check()
    w.location.z+=55;check();w.location.z-=55;check();w.location.x+=10;check();w.location.x+=10;check()
    w['index']=.7;w.update_tag();check()
    counts=[]
    for j in range(18):
        w.location.x-=1.;update();counts.append(m._live.ms)
    print('median,p95:',np.percentile(counts,[50,95]));check()
print('timing test: real keys only');bpy.ops.touchlab_live.home(station=1);w.location.z=130;bpy.ops.touchlab_live.key();s.frame_set(21);w.location.z=77;bpy.ops.touchlab_live.key();check()
for f in (1,6,12,18,20,21,5):s.frame_set(f);check()
print('unregister');m.unregister()
