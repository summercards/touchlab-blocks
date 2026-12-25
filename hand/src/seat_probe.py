"""Measure visible support over the unposed axial length of each digit."""
import sys,importlib.util,numpy as np,bpy,math
from pathlib import Path
from mathutils import Matrix,Vector
root=Path(__file__).resolve().parents[1];s=bpy.context.scene;o=s.objects;assert bpy.app.background
src=root/('touchlab_fit.py' if '--new' in sys.argv else 'touchlab_grip.py');spec=importlib.util.spec_from_file_location('seat',src);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
w=o[m.SKIN];rig=o[m.RIG];it=o[m.FRUIT];dg=bpy.context.evaluated_depsgraph_get();update=bpy.context.view_layer.update
if '--new' in sys.argv and not s.get(m.MARK):m.enable_fit(s)
m.register();s.frame_set(66);update();update();v=m._live;assert not m._error
loc=np.array(w.location)-np.array(it.location);B=np.array(w.rotation_euler.to_matrix());ax=v.axial
p0=m.mesh_points(w.data);p=w.evaluated_get(dg);T=np.array(it.matrix_world.inverted()@p.matrix_world);p1=m.mesh_points(p.data)@T[:3,:3].T+T[:3,3];dist=m.fruit_d(p1)
print('all d',round(dist.min(),4),'lift',v.lift,'timing',v.ms,'# pts',[(d,int((dist<d).sum())) for d in [.08,.15,.25,.5,1.,2.]])
for i,part in enumerate(v.parts):
    g={w.vertex_groups[m.bone(i,j)].index for j in range(3)};mask=np.array([any(a.group in g and a.weight>0. for a in ver.groups) for ver in w.data.vertices]);q=p1[mask];d=dist[mask];b=[rig.pose.bones[m.bone(i,j)] for j in range(3)];L=part[2];t=ax[i];local=(p0[mask]-part[0])@part[1];r=(np.array([np.array(j.rotation_euler) for j in b])/m.RAD).round(2);pts=np.array([np.array(rig.matrix_world@j.tail)-np.array(it.location) for j in b]);ends=np.r_[10.,L.cumsum()];print('\n',i,'L',L.round(2),'MCP',np.round(loc+B@part[0],1),'angles',r.tolist(),'tails',pts.round(1).tolist());print('band',[(int(aa),round(float(d[(t>=aa)&(t<aa+4.)].min()),2)) for aa in np.arange(6.,sum(L)-2.,4.) if ((t>=aa)&(t<aa+4.)).any()]);
    for l,h in zip(ends,ends[1:]):
        sel=(t>=l)&(t<h);k=np.argmin(np.where(sel,d,1e5));print('   %.3f at %.1f'%(d[k],t[k]),q[k].round(2),local[k].round(1),[(val,int(np.sum(sel&(d<val)))) for val in [.15,.5,1.,2.]])
    if i==4:
        axes=np.array([np.array(j.matrix.to_3x3()) for j in b]);print('thumb axes',axes.round(4))
print('scene',len(s.objects),s.frame_current,tuple(it.location),s.render.fps);m.unregister()
