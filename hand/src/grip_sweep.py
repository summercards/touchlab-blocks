"""Characterize paused, off-axis edits around the banana and release far away."""
import sys,bpy,importlib.util,math,json
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1];src=root/'touchlab_grip.py'
assert bpy.app.background
ctx=bpy.context;s=ctx.scene;o=s.objects;update=ctx.view_layer.update;dg=ctx.evaluated_depsgraph_get()
name='touchlab_grip';spec=importlib.util.spec_from_file_location(name,src);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
w=o[m.SKIN];rig=o[m.RIG];it=o[m.FRUIT];m.register();s.frame_set(66);update();update()
orig=it.location.copy();ang=it.rotation_euler.copy();bad=[];records=[];far=[]
for t in (1.,0.,.58):
    w['grip']=t;w.update_tag()
    for ax,grid in [(0,np.arange(-75.,82.,3.)),(1,np.arange(-142.,98.,4.)),(2,np.arange(-110.,111.,5.)),(3,np.arange(-45.,46.,5.))]:
        for delta in grid:
            it.location=orig;it.rotation_euler=ang
            if ax<3:it.location[ax]+=delta
            else:it.rotation_euler.z=math.radians(delta)
            update();update();assert not m._error
            actual=w.evaluated_get(dg);T=np.array(it.matrix_world.inverted()@actual.matrix_world);q=m.mesh_points(actual.data)@T[:3,:3].T+T[:3,3];g=m.fruit_d(q);k=int(g.argmin());v=m._live
            row=(t,ax,float(delta),round(float(g.min()),3),round(float(v.lift),2),int(np.argmin(v.finger_gap)),q[k].round(2).tolist());records.append(row)
            if g[k]<.03:bad.append(row)
            if ax==1 and abs(delta)>100 and v.lift>1:far.append(row)
print('tested',len(records),'overlaps',len(bad),'far',len(far),'worst',min(records,key=lambda x:x[3]))
for i in range(4):
    for t in [1.,0.,.58]:
        print(i,t,'issues',[(r[2],r[3],r[5]) for r in bad if r[0]==t and r[1]==i][:22])
(root/'review'/'grip_sweep.json').write_text(json.dumps({'bad':bad,'far':far,'tested':len(records)},ensure_ascii=False,indent=2),'utf8');m.unregister()
