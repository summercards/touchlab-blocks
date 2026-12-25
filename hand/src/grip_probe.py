from pathlib import Path
import bpy,numpy as np,sys,importlib.util,math
root=Path(__file__).resolve().parents[1];assert bpy.app.background
key='tlprobe';spec=importlib.util.spec_from_file_location(key,root/'touchlab_grip.py');m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m)
s=bpy.context.scene;o=s.objects;rig=o[m.RIG];w=o[m.SKIN];it=bpy.data.objects.new(m.FRUIT,None);s.collection.objects.link(it);it.location=(m.GX,0,0);s[m.MARK]=True;m.prop(w,'grip',.0,0.,1.,'闭合');m.register();update=bpy.context.view_layer.update
def tips(header,detailed=False):
    w.update_tag();update();update();v=m._live;assert not m._error,m._error
    print(header,'st',v.station,'lift',round(v.lift,2),'gaps',np.round(v.finger_gap,2),'time',round(v.ms,2),'x',np.round(getattr(v,'closures',[]),2))
    for i,part in enumerate(v.parts):
        b=[rig.pose.bones[m.bone(i,j)] for j in range(3)];angle=np.array([x.rotation_euler.x for x in b])/m.RAD
        pts=np.array([np.array(rig.matrix_world@x.tail)-np.array(it.location) for x in b]);t=v.axial[i];L=part[2];origin=np.array(w.location)-np.array(it.location);origin[1]-=v.lift;B=np.array(w.rotation_euler.to_matrix())
        if v.station==3:
            if i==4:q=m.opposed_xyz(part,np.array([np.array(x.matrix.to_3x3()) for x in b]),origin,B)
            else:q=m.finger_xyz(part,origin,B,angle*m.RAD,b[0].rotation_euler.z)
            d=m.fruit_d(q);edges=[-500,8,L[0],sum(L[:2]),200];mins=[d[(t>x)&(t<=y)].min() for x,y in zip(edges,edges[1:])];k=d.argmin()
            if detailed:print(i,'rot',angle.round(1),'ends',pts.round(1).tolist(),'mins',np.round(mins,1),'near',q[k].round(1),'axis',round(t[k],1))
        else:print('arch',i,angle.round(1),pts[-1,1:].round(2))
tips('old',True)
loc,ang=m.grip_home(it);w.rotation_euler=ang
for off in [0.,-4.,-8.,-12.,4.]:
    w.location=tuple(loc+np.array([off,0,0]));w['grip']=1.;tips('dx:'+str(off),True)
w.location=tuple(loc)
for t in np.linspace(0.,1.,11):w['grip']=float(t);tips(round(t,1),t in (0.,.5))
print('scene',[(x.name,tuple(round(k,1) for k in x.location)) for x in o if x.name.startswith('Studio')],w.data.name)
m.unregister()
