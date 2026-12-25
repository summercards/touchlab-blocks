from pathlib import Path
import sys,bpy,numpy as np,importlib.util
from mathutils import Euler
assert bpy.app.background
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('fit',root/'touchlab_fit.py');m=importlib.util.module_from_spec(spec);sys.modules['fit']=m;spec.loader.exec_module(m)
s=bpy.context.scene;w=s.objects[m.SKIN];w.animation_data_clear();m.register();live=m.Live(s)
for pitch,bank,vals in [(-33,-19,[.11,1.32,1.35,1.33,.4]),(-33,-19,[.11,.46,.58,.68,.28]),(-24,-14,[.25,1.3,1.35,1.35,.4]),(-22,-8,[.06,.02,1.3,1.35,.48]),(-11,0,[.03,.01,0.,-.02,.1])]:
    B=np.array(Euler((pitch*m.RAD,bank*m.RAD,0.)).to_matrix()); print('wrist',pitch,bank,vals)
    for i,p in enumerate(live.parts):
        v=vals[i];curl=.63
        if i<4:
            c=curl*(1.,.91,1.08,1.24)[i];free=np.array([4.+8.*c,7.+15.*c,4.+9.*c])+v*np.array([29.,45.,28.]);yaw=.16*(.155,.048,-.055,-.17)[i]
        else:free=np.array([5.+4.*curl,9.+9.*curl,6.+9.*curl])+v*np.array([14.,32.,31.]);yaw=.24*.16
        a=np.minimum(free,[69.,83.,66.])*m.RAD;q=m.finger_xyz(p,np.zeros(3),B,-a,yaw);print(i,'min',q[q[:,2].argmin()].round(2),'end',q[live.axial[i].argmax()].round(2))
m.unregister()
