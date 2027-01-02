"""Reopen the compressed lab and measure physics, visible meshes, and counterfactuals."""
from pathlib import Path
import sys,csv,json,bpy,numpy as np
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as plugin
plugin.register()
from touchlab_tissue import pickup as p,pickup_lab as lab,palm,cushion
bpy.ops.wm.open_mainfile(filepath=str(root/'Pickup.blend'))
s=bpy.context.scene
sim=cushion.solver(plugin.flow,plugin.fixed)
obs=palm.objects(s)
assert len(obs['rig'].data.bones)==20
ball,hand=obs['gel'],obs['hand']
assert not ball.parent and not ball.constraints and not ball.animation_data and not ball.data.shape_keys
def vertices(o):
    a=np.empty(len(o.data.vertices)*3,'f')
    o.data.vertices.foreach_get('co',a)
    return a.reshape(-1,3)
rows=[]
for f in range(1,p.END+1):
    s.frame_set(f)
    data=lab.state(s)
    info=data['info']
    run=lab.solve(s,sim)[0]
    r=run.at(f)
    n=r['normal']
    loads=n[:15].reshape(5,3).sum(1)
    h=vertices(hand)
    mesh=vertices(ball)
    assert np.max(np.abs(mesh-data['xyz']))<1.e-5
    # Closest visible palm vertex, excluding the finger meshes.
    hp=h[:len(run.model.skin)]
    bvh=BVHTree.FromPolygons(mesh.tolist(),sim.surface.faces.tolist(),all_triangles=True)
    nearest=np.argsort(p.norm(hp-info['center']))[:100]
    gap=min(bvh.find_nearest(pt)[3] for pt in hp[nearest])
    phalanx=p.norm(np.diff(r['chain'],axis=1))
    err=abs(phalanx-run.model.lengths).max()*1000.
    assert np.isfinite(h).all() and np.isfinite(mesh).all()
    assert (p.norm(r['ft'])<=run.mu*n+1.e-6).all()
    row=dict(frame=f,time_s=r['time'],drive=info['drive'],ball_bottom_mm=info['height'],
             palm_N=n[15],table_N=n[16],friction_sum_N=info['friction'],contact_count=len(info['contacts']),
             palm_gap_mm=gap,hand_bottom_mm=h[:,2].min(),length_error_mm=err,volume_error=abs(data['volume_error']),
             speed_m_s=info['speed'],net_N=p.norm(r['net']))
    row.update(zip(('X_mm','Y_mm','Z_mm'),info['center']))
    row.update(zip(('index_N','middle_N','ring_N','little_N','thumb_N'),loads))
    row.update({'N_%02d'%j:v for j,v in enumerate(n[:15])})
    rows.append(row)
    if f in (1,40,60,72,100,150,181):
        print(f,'hand',row['hand_bottom_mm'],'palm gap',gap,'loads',loads,flush=True)
assert abs(rows[0]['table_N']-run.cfg.g*run.cfg.mass)<.001
lift=next(i for i,row in enumerate(rows) if row['table_N']==0 and row['ball_bottom_mm']>.5)
held=rows[lift:]
checks=dict(lift_frame=lift+1,first_palm=next(row['frame'] for row in rows if row['palm_N']>.01),
    min_palm_N=min(row['palm_N'] for row in held),maximum_gap_mm=max(row['palm_gap_mm'] for row in held),
    min_hand_height_mm=min(row['hand_bottom_mm'] for row in rows),
    max_length_error_mm=max(row['length_error_mm'] for row in rows),
    max_volume_error=max(row['volume_error'] for row in rows),
    minimum_finger_N=min(min(row[k] for k in ('index_N','middle_N','ring_N','little_N','thumb_N')) for row in held),
    final_height_mm=rows[-1]['ball_bottom_mm'],final_palm_N=rows[-1]['palm_N'],final_net_N=rows[-1]['net_N'])
print(checks,flush=True)
assert checks['min_palm_N']>0 and checks['minimum_finger_N']>0 and checks['final_height_mm']>65.
assert checks['max_length_error_mm']<.001 and checks['final_net_N']<.01
assert all(row['table_N']==0 for row in held)
with (root/'Pickup.csv').open('w',newline='',encoding='utf-8-sig') as out:
    writer=csv.DictWriter(out,list(rows[0]))
    writer.writeheader()
    for row in rows:writer.writerow({k:round(float(v),8) for k,v in row.items()})
checks['tests']={}
traces=[]
for title,grip,mu,release in [('weak',.55,.68,False),('release',1.,.68,True),('open',0.,.68,False),('low_friction',1.,.01,False),('standard',1.,.68,False)]:
    s['tp_release']=release
    s['tp_mu']=mu
    s['tp_grip']=grip
    s.frame_set(181)
    rr=lab.solve(s,sim)[0]
    a=rr.at(181)
    report=dict(peak_center_mm=max(sample['x'][2] for sample in rr.history)*1000,
                final_center_mm=1000*a['x'][2],palm_N=a['normal'][15],floor_N=a['normal'][16],
                grip=grip,mu=mu,release=release)
    checks['tests'][title]=report
    for idx,sample in enumerate(rr.history,1):
        n=sample['normal']
        trace=dict(test=title,frame=idx,time_s=sample['time'],mass_kg=rr.cfg.mass,mu=mu,drive=sample['grip'],
             release=int(release),palm_N=n[15],table_N=n[16],hand_N_sum=sum(n[:16]),
             hand_friction_N_sum=sum(p.norm(sample['ft'][:16])),net_N=p.norm(sample['net']),
             speed_m_s=p.norm(sample['v']))
        trace.update(zip(('X_mm','Y_mm','Z_mm'),sample['x']*1000))
        trace.update(zip(('index_N','middle_N','ring_N','little_N','thumb_N'),n[:15].reshape(5,3).sum(1)))
        traces.append(trace)
    print(title,report,flush=True)
    if title=='release':assert report['peak_center_mm']>95
    if title!='standard':assert report['floor_N']>0 and report['palm_N']==0
    else:assert abs(report['final_center_mm']-rows[-1]['Z_mm'])<1.e-4
with (root/'Pickup-Controls.csv').open('w',newline='',encoding='utf-8-sig') as out:
    writer=csv.DictWriter(out,list(traces[0]))
    writer.writeheader()
    for row in traces:
        writer.writerow({k:(round(float(v),8) if k!='test' else v) for k,v in row.items()})
ref=p.Run(run.model,run.cfg,sub=32)
checks['half_step_final_displacement_mm']=p.norm(ref.at(181)['x']-run.at(181)['x'])*1000
assert checks['half_step_final_displacement_mm']<1.
for f in (155,1,58,181):
    s.frame_set(f)
    assert abs(lab.state(s)['info']['height']-rows[f-1]['ball_bottom_mm'])<.001
(root/'pickup-tests.json').write_text(json.dumps(checks,indent=2,default=float))
# Exercise the earlier gravity scene with the new bundle too.
bpy.ops.wm.open_mainfile(filepath=str(root/'Gravity.blend'))
from touchlab_tissue import gravity_lab
for scene in sorted(bpy.data.scenes,key=lambda ob:ob.name):
    bpy.context.window.scene=scene
    scene.frame_set(121)
    record=gravity_lab.state(scene)['info']
    print(scene.name,record['status'])
    assert (record['status']=='落台')==(scene['tg_case']==2)
plugin.unregister()
print('PASS')

