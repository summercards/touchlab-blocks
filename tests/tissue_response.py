"""Check Tissue in a clean background session using manual wrist moves."""
import sys,bpy,numpy as np,json,math
from pathlib import Path
q=Path(__file__).resolve().parent
if '--' in sys.argv and sys.argv[-1]!='--':sys.path.insert(0,sys.argv[-1])
import touchlab_tissue as t
t.register()
f=t.flow
c=bpy.context
s=bpy.data.scenes.new('Bench');c.window.scene=s
f.stage(s,c,False);s['flow_live']=False;s['flow_demo']=False;s['flow_prewet']=0;s.render.fps=24;f.preset(s,6)
t.configure(s)
s['tissue_jelly']=.32
s['ball_soft']=1.;s['ball_damp']=.46
o=f.roles(s);w=o['wrist'];o['tube']['pressure']=0.
w['open']=.87;w['grip']=.26;w['force']=.95;w['pad_soft']=.83
def move(z,x=0,y=-77,rx=4):
    w.location=x,y,z;w.rotation_euler=(math.radians(rx),0,0);w.update_tag()
def sample(v):
    e=v.soft
    return np.round([e.peak,e.squash,e.tissue_drag,min(v.clearances),v.palm_gap,v.touch_count,v.palm_nodes,v.palm_press,v.squeeze[0]],4).tolist()
def init():
    move(250);c.view_layer.update()
    return f.reset(s)
def run(v,n):
    for i in range(n):v.update(s,1/24)
    return sample(v)
v=init()
for z in (255,241,227,219,211,207,203,199,195,191,183):
    move(z,y=-140,rx=-8);v.update(s,0.);print('FINGER',z,sample(v),flush=True)
data={}
for key,values in [('force',[0.,.2,.4,.6,.8,1.]),('tissue_stiff',[0.,.38,1.]),('ball_soft',[0.,.5,1.])]:
    obj=w if key=='force' else s
    old=obj[key];rows=[]
    for value in values:
        obj[key]=value;v=init();move(138)
        v.update(s,0.)
        rows.append(sample(v))
    obj[key]=old
    print(key,rows,flush=True)
    data[key]=rows
for grip in (0.,.85):
    s['tissue_traction']=grip;v=init();move(138)
    early=run(v,3);late=run(v,27)
    for i in range(1,8):
        move(138,x=-2*i);slide=run(v,1)
    move(260)
    off=[run(v,n) for n in (1,3,8,12,36)]
    rows=[early,late,slide]+off
    print('CYCLE',grip,rows,flush=True)
    data[str(grip)]=rows
assert all(a[0]<b[0] for a,b in zip(data['force'],data['force'][1:]))
assert data['tissue_stiff'][0][0]>data['tissue_stiff'][-1][0]
assert data['ball_soft'][0][0]==0. and data['ball_soft'][1][0]<data['ball_soft'][2][0]
# The Jelly volume constraint itself permits lateral motion without friction.
# Check the extra displacement caused by grip, then isolate the dry layer.
assert late[0]>early[0] and slide[2]>data['0.0'][2][2]+1.
s['tissue_jelly']=0.
s['tissue_traction']=0.
v=init();move(138);run(v,12);move(138,x=-10)
assert run(v,1)[2]==0.
assert all(a[0]>b[0] for a,b in zip(off,off[1:])) and off[-1][0]<.05
assert not f._errors and not t.fixed._error
print('PASS TISSUE',flush=True)
if '--' in sys.argv and len(sys.argv)>sys.argv.index('--')+2:Path(sys.argv[sys.argv.index('--')+1]).write_text(json.dumps(data,indent=1),'utf8')
t.unregister()