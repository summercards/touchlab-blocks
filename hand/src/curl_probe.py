from pathlib import Path
import bpy,sys,numpy as np,importlib.util,math
base=Path(__file__).resolve().parents[1]
p=base/'touchlab_live.py';spec=importlib.util.spec_from_file_location('probing',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
s=bpy.context.scene;o=s.objects;r=o[m.RIG];w=o[m.SKIN];a=o[m.HARD];parts,palm=m.rig_parts(r,w)
B=np.array(w.rotation_euler.to_matrix());origin=np.array(w.location)-np.array(a.location);gap=r['gap']
def clearance(q):return q[:,2]-m.hard_height(q[:,0],q[:,1])
pp=palm@B.T+origin;ppd=clearance(pp);print('palm',ppd.min(),pp[ppd.argmin()]);origin[2]+=gap-ppd.min()
for i,p in enumerate(parts):
 t=p[3].sum(1)+p[6][:,1]; print(i,'base',np.round(origin+B@p[0],1),np.round([t.min(),t.max()],2))
 L=p[2];ends=[-100,7,L[0]-4,L[0]+5,sum(L[:2])-2,sum(L[:2])+4,190]
 for A in [[-26.36,1.43,.69],[-7,0,0],[0,0,0],[4,32,21],[8,31,22],[12,34,25],[12,43,30],[17,39,33]]:
    q=m.finger_xyz(p,origin,B,-np.array(A)*math.pi/180.,0.);d=clearance(q);k=d.argmin();print(A, 'mins',np.round([d[(t>l)&(t<=h)].min() for l,h in zip(ends,ends[1:])],2).tolist(),'minAt',round(t[k],1),np.round(q[k,1:],1),'tip',np.round(q[t.argmax(),1:],2))
