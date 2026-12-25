import sys,importlib.util,numpy as np,bpy,math
from pathlib import Path
from mathutils import Matrix,Vector
root=Path(__file__).resolve().parents[1];s=bpy.context.scene;o=s.objects;assert bpy.app.background
src=root/'touchlab_grip.py';spec=importlib.util.spec_from_file_location('fit_lab',src);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
w=o[m.SKIN];rig=o[m.RIG];it=o[m.FRUIT];v=m.Live(s);origin=np.array(w.location)-np.array(it.location);B=np.array(w.rotation_euler.to_matrix());ax=v.axial

def segment_report(d,t,L,e):
    return [[round(float(np.min(d[ok])),2),round(float(t[np.argmin(np.where(ok,d,1e3))]),2)] for ok in [(t>=l)&(t<r) for l,r in zip(e,e[1:])]]

def trial(i,yaw,lo,thumb=None):
    part=v.parts[i];t=ax[i];L=part[2];bounds=np.r_[10.,L.cumsum()+.01]
    if i==4:bounds=np.r_[12,51.,74.,100.]
    a=np.zeros(3);ref=part[1];t1=t
    def pose():
        if i<4:
            q=m.finger_xyz(part,origin,B,-a*m.RAD,yaw);r=ref@m.rot_z(yaw)
            ends=origin+B@part[0]+(np.column_stack((np.zeros(3),np.cos(a.cumsum()*m.RAD),-np.sin(a.cumsum()*m.RAD)))@r.T@B.T*L[:,None]).cumsum(0)
        else:
            rot=[];prev=Matrix.Identity(3)
            for j,pr in enumerate(thumb):
                f=m.thumb_axes(pr,((-.2,-1.,.15),(-.14,-.58,-.85),(-.11,.1,-1.))[j]).to_matrix();prev=prev@f@Matrix.Rotation(-a[j]*m.RAD,3,'X')@f.transposed();rot.append(np.array(prev@f))
            u=np.array(rot);q=m.opposed_xyz(part,u,origin,B);ends=origin+B@part[0]+(u[:,:,1]@B.T*L[:,None]).cumsum(0)
        return m.fruit_d(q),ends,q
    if i==4:
        d,ends,q=pose();print('raw',ends.round(1).tolist(),segment_report(d,t,L,bounds),[(int(aa),round(float(d[(t>=aa)&(t<aa+4.)].min()),2)) for aa in np.arange(46.,95.,4.)])
    for j in range(3):
        if j==0 and i==4:continue
        left,right=(-42.,42.) if i==4 else (0.,[87.,101.,78.][j]);ok=(t>=bounds[j])&(t<bounds[j+1])
        for _ in range(13):
            a[j]=(left+right)*.5;d,ends,q=pose()
            if d[ok].min()>lo[j]:left=a[j]
            else:right=a[j]
        a[j]=left
    d,ends,q=pose();print('i',i,'yaw',yaw,'angles',np.round(a,1),'ends',ends.round(1).tolist(),'absolute min',round(float(d.min()),3),'mins',segment_report(d,t,L,bounds));print('band',[(int(aa),round(float(d[(t>=aa)&(t<aa+4.)].min()),2)) for aa in np.arange(6.,sum(L)-2.,4.) if ((t>=aa)&(t<aa+4.)).any()])
for i,yaw in enumerate([.08,.024,-.021,-.02]):
    trial(i,yaw,[-1.05,-1.18,-1.18])
for thumb in [((-.49,.475,-.735),(-.27,.73,-.65),(.015,.98,.05)),((-.515,.46,-.724),(-.2,.71,-.67),(.08,.98,-.07)),((-.55,.4,-.733),(-.22,.72,-.66),(.05,.98,-.1)),((-.49,.39,-.78),(-.21,.71,-.67),(.04,.98,-.1))]:
    trial(4,0.,[-.4,-1.2,-1.25],thumb)
