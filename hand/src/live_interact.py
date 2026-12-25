import bpy,sys,math
from pathlib import Path
import numpy as np
m=sys.modules['_touchlab_live_session'];s=bpy.context.scene;w=s.objects[m.SKIN];rig=s.objects[m.RIG];pad=s.objects[m.SOFT];water=s.objects[m.WATER]
assert (Path(base)/'TouchLab_Live.blend').samefile(bpy.data.filepath)
assert s.frame_current==1 and not bpy.context.screen.is_animation_playing and len(bpy.data.actions)==0 and not bpy.data.is_dirty and tuple(w.location)==(-445.,-168.,86.), 'Already being edited, leaving the workspace alone.'
update=bpy.context.view_layer.update;dg=bpy.context.evaluated_depsgraph_get()
def state(label):
    update();update();v=m._live
    assert not m._error and s.frame_current==1 and len(bpy.data.actions)==0
    actual=rig.evaluated_get(dg);b=actual.pose.bones['Index.03.R'];tip=actual.matrix_world@b.tail
    dent=np.max(m.mesh_points(pad.data)[:,2]-m.mesh_points(pad.evaluated_get(dg).data)[:,2]);wave=np.ptp(m.mesh_points(water.evaluated_get(dg).data)[:,2]-m.mesh_points(water.data)[:,2]);print(label,s.frame_current,len(bpy.data.actions),v.ticks,round(tip.z,2),round(float(dent),3),round(float(wave),3),round(v.drag,2))
    return float(tip.z),float(dent),float(wave),float(v.drag)
original=w.location.copy();ang=w.rotation_euler.copy()
try:
    aa=state('hard');w.location.z+=54;bb=state('free');assert bb[0]-aa[0]<49 and m._live.hits==0
    w.location=(0,-166,78);cc=state('soft');assert cc[1]>5
    w.location.z+=50;dd=state('release');assert dd[1]<cc[1]
    w.location=(428.,-162.,74.);w.rotation_euler.x=math.radians(-4);ee=state('water');w.location.x+=12;ff=state('sweep');assert ff[2]>.1 and ff[3]>1
finally:
    w.location=original;w.rotation_euler=ang;gg=state('restored');print('restored',m._live.hits,'error',m._error,'frame',s.frame_current,'actions',len(bpy.data.actions),'dirty',bpy.data.is_dirty)
