from pathlib import Path
import sys,types,bpy,numpy as np,math
s=bpy.context.scene; o=s.objects;root=Path(__file__).resolve().parents[1]
assert bpy.app.background and s.get('tl_gray_v23')
m=types.ModuleType('test_still');sys.modules[m.__name__]=m
src=root/('review/still_solver.py' if '--test' in sys.argv else 'touchlab_gray.py');exec(compile(src.read_text('utf8'),str(src),'exec'),m.__dict__)
w=o[m.SKIN];r=o[m.RIG];b=o[m.FRUIT];s.frame_set(64);w.animation_data_clear();b.animation_data_clear();b.location=(1520,0,0);loc,ang=m.grip_home(b);w.rotation_euler=ang;v=m.Live(s)
def go():v.update(s,m.signature(s),m.perf_counter())
if '--wave' not in sys.argv:
 for dx in ([0,2,4,6] if '--wide' in sys.argv else [0]):
  for z in range(-55,56,5):
   w.location=loc+[dx,0,z];go();q=np.array([r.pose.bones[m.bone(i,j)].rotation_euler.x for i in range(4) for j in range(3)])
   print('fruit',dx,z,v.bands,round(v.lift,3),np.round(v.finger_gap,2),np.round(-q*57.296).astype(int),round(v.ms,2))
if '--fruit' not in sys.argv:
 for k,val in zip(m.CTRL,[.19,1.34,1.35,1.34,.22]):w[k]=val
 w['curl']=.63;w['spread']=.16;w['grip']=0.
 for pitch,roll,y,z,ix in [(-36,-26,-129,168,.19),(-36,-26,-121,168,.19),(-36,-26,-119,168,.31),(-29,-21,-128,155,.40),(-29,-14,-127,150,.43),(-25,-10,-127,142,.42),(-22,-6,-132,137,.46),(-20,0,-134,130,.47),(-16,0,-138,121,.52),(-10,0,-143,106,.53)]:
  w.rotation_euler=np.radians([pitch,roll,0]);w['index']=ix;rows=[]
  for x in np.arange(-41,42,2):
   w.location=(-760+x,y,z);go();a=np.array([r.pose.bones[m.bone(0,j)].rotation_euler.x for j in range(3)]);p=m.finger_xyz(v.parts[0],np.array([x,y,z+v.lift]),np.array(w.rotation_euler.to_matrix()),a,w['spread']*.155);q=p[(p[:,2]-m.hard_height(*p[:,:2].T)).argmin()];rows.append([v.hits,v.lift,v.finger_gap[0],min(v.finger_gap[1:]),*q,*(-a*57.296)])
  d=np.array(rows);print('ridge',pitch,roll,y,z,ix,'min',d.min(0).round(2),'max',d.max(0).round(2),'step',abs(np.diff(d[:,7:],axis=0)).max().round(2))
