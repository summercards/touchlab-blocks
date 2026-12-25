from pathlib import Path
import sys,types,bpy,numpy as np
from mathutils.bvhtree import BVHTree
s=bpy.context.scene;o=s.objects;ctx=bpy.context;assert bpy.app.background and s.get('tl_fixed_v24')
m=types.ModuleType('fixed_test');sys.modules[m.__name__]=m;exec(bpy.data.texts['touchlab_fixed.py'].as_string(),m.__dict__);m.register();w=o[m.SKIN];rig=o[m.RIG];dg=ctx.evaluated_depsgraph_get();update=ctx.view_layer.update
text=Path(__file__).with_name('fit_verify.py').read_text('utf8');exec(text[text.index('def refresh():'):text.index('m.register();move(1)')]);move(1)
objs=[w]+[o['TL.Nail.'+label] for label in m.DIGITS];arrays=[];start=0
for ob in objs:arrays.append(tris(ob)+start);start+=len(xyz(ob))
sets=[]
for i in range(5):
 part=m._live.parts[i];mask=np.zeros(len(w.data.vertices),bool);mask[part[9]]=part[8].sum(1)>.8;ft=arrays[0];sets.append(np.vstack([ft[mask[ft].all(1)],arrays[i+1]]))
issues=[];small=999;travel=[]
for z in range(77,143):
 w.location.z=z;refresh();v=m._live;p=np.vstack([xyz(ob) for ob in objs]);travel.append(tips()-np.array(w.location));assert s.frame_current==1 and v.bands==14 and v.lift<.001
 for i,part in enumerate(v.parts):
  local=v.skin_axes[i];d=m.fruit_d(p[part[9]]-np.array(o[m.FRUIT].location));small=min(small,*[int(np.count_nonzero(band&(local[:,2]<-1.)&(d<.21))) for band in v.pad_masks[i]])
 trees=[mesh_tree(p,faces) for faces in sets]
 for i in range(5):
  for j in range(i+1,5):
   overlap=trees[i].overlap(trees[j]);
   if overlap:issues.append((z,i,j,len(overlap)))
print('cross',len(issues),issues[:8],'minimum patch',small,'max step',np.linalg.norm(np.diff(travel,axis=0),axis=2).max(0))
move(193);values=[]
for x in range(-91,88):
 w.location.x=-760+x;refresh();v=m._live;assert s.frame_current==193 and v.lift<.001 and v.hits==1 and v.finger_gap[0]<.6,(x,v.lift,v.hits,v.finger_gap);values.append(tips()[0,2])
print('paused heights',np.ptp(values));assert not issues and small>10 and np.ptp(values)>18;m.unregister()
