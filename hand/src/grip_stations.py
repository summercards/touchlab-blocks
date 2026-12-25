"""Same-frame interaction plus two-key authoring tests, no rendering or baking."""
from pathlib import Path
import sys,importlib.util,math,time,json
import bpy,numpy as np
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1];assert bpy.app.background
p=root/'touchlab_grip.py';spec=importlib.util.spec_from_file_location('touchlab_live',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
s=bpy.context.scene;o=s.objects;dg=bpy.context.evaluated_depsgraph_get();update=bpy.context.view_layer.update
assert s.get(m.MARK) and len(bpy.data.actions)==1 and bpy.app.background
sample=o[m.SKIN].animation_data.action
o[m.SKIN].animation_data_clear();bpy.data.actions.remove(sample);s.frame_set(1)
m.register();w=o[m.SKIN];rig=o[m.RIG];soft=o[m.SOFT];water=o[m.WATER];arch=o[m.HARD]
update();update()
assert not bpy.data.actions[:]
assert len(water.data.shape_keys.key_blocks)==len(soft.data.shape_keys.key_blocks)==2

def xyz(ob):
    obj=ob.evaluated_get(dg);M=np.array(obj.matrix_world);return m.mesh_points(obj.data)@M[:3,:3].T+M[:3,3]

def triangles(ob):
    d=ob.evaluated_get(dg).data;t=np.empty(len(d.loop_triangles)*3,np.int32);d.loop_triangles.foreach_get('vertices',t);return t.reshape(-1,3)

def compute():
    update();update()
    assert not m._error,m._error

def home(i):assert bpy.ops.touchlab_live.home(station=i)=={'FINISHED'};compute()

def tip():
    r=rig.evaluated_get(dg);return np.array([tuple(r.matrix_world@r.pose.bones[m.bone(i,2)].tail) for i in range(5)])

def press():return float(np.max(m.mesh_points(soft.data)[:,2]-m.mesh_points(soft.evaluated_get(dg).data)[:,2]))

def wave():return float(np.ptp(m.mesh_points(water.data)[:,2]-m.mesh_points(water.evaluated_get(dg).data)[:,2]))

def tick(n,dt=.035):
    for j in range(n):
        m._live.t-=dt;m._time_step();compute()

ids=[w]+sorted([x for x in o if x.name.startswith('TL.Nail.')],key=lambda x:x.name)
tris=[];k=0
for obj in ids:tris.append(triangles(obj)+k);k+=len(xyz(obj))
tri=np.vstack(tris);obs=[[arch]+[x for x in o if x.name.startswith('01   Porcelain')],[soft]+[x for x in o if x.name.startswith('02   Porcelain')],[x for x in o if x.name.startswith(('03   Basin','03   Gold lip','03   Lagoon'))]]
cache={};report={'intersections':[],'same_frame':int(s.frame_current),'poses':0,'solver_ms':{},'keys_initial':len(bpy.data.actions)}

def collide(index,label):
    report['poses']+=1;p=np.vstack([xyz(x) for x in ids]);assert np.isfinite(p).all()
    for ob in obs[index]:
        b=xyz(ob);bmin=b.min(0)-.001;bmax=b.max(0)+.001
        if np.any(bmax<p.min(0)) or np.any(bmin>p.max(0)):continue
        key=ob.name+str(tuple(ob.location))
        if ob!=soft and key in cache:bt=cache[key]
        else:
            bt=BVHTree.FromPolygons(b.tolist(),triangles(ob).tolist(),all_triangles=True)
            if ob!=soft:cache[key]=bt
        subset=((p[:,2]<bmax[2]+.01)&(p[:,0]<bmax[0]+.01)&(p[:,0]>bmin[0]-.01)&(p[:,1]<bmax[1]+.01)&(p[:,1]>bmin[1]-.01))
        faces=tri[np.any(subset[tri],axis=1)]
        if not len(faces):continue
        remap,inx=np.unique(faces.ravel(),return_inverse=True);pp=p[remap]
        ht=BVHTree.FromPolygons(pp.tolist(),inx.reshape(-1,3).tolist(),all_triangles=True)
        pairs=ht.overlap(bt)
        if pairs:
            hit=p[faces[[pair[0] for pair in pairs]]].reshape(-1,3).mean(axis=0)
            data=[label,ob.name,len(pairs),np.round(hit,2).tolist(),[round(x,1) for x in w.location]]
            report['intersections'].append(data)
            if len(report['intersections'])<7:print('HIT',data,flush=True)

for i in range(3):
    home(i);t=[];start=w.location.copy();ref=tip();tilt=rig.pose.bones['Index.01.R'].rotation_euler.x
    print('station',i,'tip on',ref[0],flush=True)
    w.location.z+=68;compute();off=tip();offtilt=rig.pose.bones['Index.01.R'].rotation_euler.x
    if i==0:
        report['hard_contact_angle_change_degrees']=round(math.degrees(tilt-offtilt),3);assert abs(tilt-offtilt)>.05
        w.location=start;compute();before=tip();arch.location.z+=11.;compute();rise=tip()[0,2]-before[0,2];arch.location.z-=11.;compute()
        print('rise',rise);report['hard_object_moved_11mm_tip_rise']=round(float(rise),3);assert rise>7.
        w.location.z+=65.;compute();before=tip();w['index']=.72;w.update_tag();compute();moved=np.linalg.norm(tip()-before,axis=1)
        report['manual_index_curl_deltas_mm']=np.round(moved,3).tolist();assert moved[0]>8. and moved[1:].max()<.01
        w['index']=0.;w.update_tag();compute()
    for j in range(36):
        t0=j/35.;w.location=(start.x+20*math.sin(t0*6.),start.y-19+37*t0,start.z+40.-59.*math.sin(math.pi*t0));compute()
        t.append(m._live.ms);collide(i,'sweep%d/%d'%(i,j))
    home(i)
    for j in range(20):
        t0=j/19.;w.location=(start.x+12*math.sin(t0*5),start.y-8.+7*t0,start.z-3.);w.rotation_euler[1]=.1*math.sin(t0*6);w.rotation_euler[2]=.11*math.cos(t0*5);w['middle']=t0*.57;w['index']=t0*.45;w.update_tag();compute()
        t.append(m._live.ms);collide(i,'twist%d/%d'%(i,j))
    home(i);w.location.z-=38.;compute();collide(i,'overdrive%d'%i)
    report['solver_ms'][m.NAMES[i]]=[round(float(x),2) for x in np.percentile(t,[50,95])]
    home(i)
    if i==1:
        pre=press();w.location.z+=60;compute();mid=press();tick(28);after=press()
        report['pad_loaded_released_rest_mm']=[round(v,3) for v in [pre,mid,after]];assert pre>8 and after<.15
    if i==2:
        home(2);w.location.x+=13;compute();lagged=tip();water1=wave();lag=m._live.drag;tick(24);settled=tip();w.location.z+=56;compute();tick(48);water2=wave()
        report['water_lag_then_settle_mm']=round(float(np.max(np.linalg.norm(settled-lagged,axis=1))),3);report['water_ripple_then_rest_mm']=[round(water1,3),round(water2,3)]
        print('lag',lag,report['water_lag_then_settle_mm'],water1,water2)
        assert report['water_lag_then_settle_mm']>3. and water1>1. and water2<.12
assert int(s.frame_current)==report['same_frame'] and len(bpy.data.actions)==0
home(1);w.location.z=130;bpy.ops.touchlab_live.key();s.frame_set(21);w.location.z=77;w['little']=.42;w.update_tag();bpy.ops.touchlab_live.key();compute()
report['animation_test']=[]
for f in [1,6,11,14,16,18,20,21,1]:
    s.frame_set(f);compute();report['animation_test'].append([f,round(w.location.z,2),round(press(),2)]);collide(1,'key:%d'%f)
assert report['animation_test'][0][-1]<.01 and report['animation_test'][-2][-1]>7. and len(bpy.data.actions)==1
assert not rig.animation_data and not soft.data.shape_keys.animation_data and not water.data.shape_keys.animation_data
report['keys_after']=len(bpy.data.actions);print('report',str(report)[:1800],flush=True)
(root/'review'/'grip_stations.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
m.unregister();assert not report['intersections']
