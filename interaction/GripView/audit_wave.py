"""Load the actual install zip and saved scene. No data from videos are used."""
from pathlib import Path
import csv,sys,json,bpy,numpy as np
from dataclasses import replace
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as plugin
plugin.register()
from touchlab_tissue import wave_ball as w,wave_lab as lab,palm,cushion,gravity_lab
bpy.ops.wm.open_mainfile(filepath=str(root/'Wave.blend'))
s=bpy.context.scene
sim=cushion.solver(plugin.flow,plugin.fixed)
obs=palm.objects(s)
ball=obs['gel']
assert not ball.parent and not ball.constraints and not ball.animation_data and not ball.data.shape_keys
assert len(obs['rig'].data.bones)==20
def trace(slow):
    rows=[]
    s['tw_slow']=slow
    for f in range(1,242):
        s.frame_set(f)
        d=lab.state(s)
        run=lab.solve(s,sim)[0]
        r=run.at(f)
        assert np.max(abs(plugin.flow.getpts(ball.data)-d['xyz']))<.0001
        assert abs(d['volume_error'])<.0001
        normals=r['normal']
        assert all(normals>=0) and abs(normals[16]-r['floor'].sum())<1.e-6
        assert (w.norm(r['ft'])<=normals*np.r_[np.full(16,run.cfg.mu),.62]+1.e-6).all()
        assert d['xyz'][:,2].min()>=-.0001
        i=d['info']
        row=dict(frame=f,time_s=r['time'],ball_height_mm=i['size_z'],width_x_mm=i['size_x'],
                 width_y_mm=np.ptp(d['xyz'][:,1]),clearance_mm=i['height'],vx=r['v'][0],vy=r['v'][1],vz=r['v'][2],
                 center_z_mm=r['x'][2]*1000,floor_N=i['floor'],palm_N=i['palm'],hand_normal_N=i['normal'],
                 friction_N=i['friction'],skin_max_mm=abs(r['y'][0]).max()*1000,deep_max_mm=abs(r['y'][1]).max()*1000,
                 skin_speed_m_s=abs(r['vel'][0]).max(),deep_speed_m_s=abs(r['vel'][1]).max(),
                 volume_error=abs(d['volume_error']))
        row.update(zip(('index_N','middle_N','ring_N','little_N','thumb_N'),normals[:15].reshape(5,3).sum(1)))
        rows.append(row)
    with (root/('Landing.csv' if slow else 'Wave.csv')).open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,list(rows[0]))
        writer.writeheader()
        for row in rows:writer.writerow({k:round(float(v),8) for k,v in row.items()})
    return run,rows
main,rows=trace(False)
assert rows[119]['palm_N']>0 and rows[119]['clearance_mm']>85 and min(rows[119][k] for k in ('index_N','middle_N','ring_N','little_N','thumb_N'))>0.
slow,impact=trace(True)
assert all(abs(impact[4*i]['ball_height_mm']-rows[138+i]['ball_height_mm'])<.0001 for i in range(61))
assert all(row['hand_normal_N']==0 for row in impact[6:])
peak=min(impact,key=lambda q:q['ball_height_mm'])
first=next(row for row in impact if row['floor_N']>0)
tests=dict(first_touch_s=first['time_s'],min_height_mm=peak['ball_height_mm'],width_at_min_mm=peak['width_x_mm'],
           min_height_time_s=peak['time_s'],floor_peak_N=max(x[1] for x in slow.peaks),end_height_mm=rows[-1]['ball_height_mm'],
           end_floor_N=rows[-1]['floor_N'],max_volume_error=max(r['volume_error'] for r in impact+rows),
           held_clearance_mm=rows[119]['clearance_mm'],hold_palm_N=rows[119]['palm_N'])
print(tests,flush=True)
assert peak['ball_height_mm']<rows[-1]['ball_height_mm']<128 and peak['width_x_mm']>rows[-1]['width_x_mm']
assert abs(tests['end_floor_N']-.46*9.81)<.12
assert any(row['floor_N']==0 and row['skin_speed_m_s']>.06 for row in impact if row['time_s']>peak['time_s'])
for f in (10,45,230):
    s.frame_set(f)
    current=lab.state(s)['xyz'].copy()
    for k in range(4):
        s['tw_field']=k
        d=lab.state(s)
        assert np.allclose(current,d['xyz']) and np.isfinite(d['heat']).all()
conditions={}
for name,kw in [('no_grip',dict(grip=0)),('slick',dict(mu=.18)),('hold',dict(release=False)),
        ('zero_gravity',dict(drop=True,g=0)),('light',dict(drop=True,mass=.28)),('normal',dict(drop=True)),
        ('heavy',dict(drop=True,mass=.72)),('damped',dict(drop=True,damping=1.8)),
        ('no_coupling',dict(drop=True,coupling=0.)),('double_rate',dict()),
        ('stiff_light',dict(drop=True,height=.18,tension=2.4,damping=2.5,mass=.22))]:
    cfg=replace(w.Settings(),**kw)
    run=w.Run(main.model,cfg,24 if name=='double_rate' else 12)
    last=run.at(241)
    xyz,_,_=lab.shape(sim.surface,run,last,0)
    result=dict(final_height_mm=float(np.ptp(xyz[:,2])),floor_N=last['normal'][16],center_at_2s_mm=1000*run.at(121)['x'][2],
                peak_floor_N=max(x[1] for x in run.peaks),max_deep_mm=max(abs(q['y'][1]).max() for q in run.history)*1000,
                max_skin_mm=max(abs(q['y'][0]).max() for q in run.history)*1000,
                params=kw,steps_s=1./run.dt)
    conditions[name]=result
    print(name,result['final_height_mm'],result['floor_N'],result['peak_floor_N'],result['center_at_2s_mm'],flush=True)
assert conditions['zero_gravity']['max_skin_mm']==0
assert conditions['light']['final_height_mm']>conditions['normal']['final_height_mm']>conditions['heavy']['final_height_mm']
assert conditions['hold']['floor_N']==0 and conditions['no_grip']['center_at_2s_mm']<65 and conditions['slick']['center_at_2s_mm']<65
assert conditions['no_coupling']['max_deep_mm']==0 and conditions['normal']['max_deep_mm']>1.
assert abs(conditions['double_rate']['final_height_mm']-tests['end_height_mm'])<1.
tests['controls']=conditions
bpy.ops.wm.open_mainfile(filepath=str(root/'Pickup.blend'))
s=bpy.context.scene
s.frame_set(181)
assert gravity_lab.state(s)['info']['height']>75.
tests['legacy_pickup']=True
plugin.unregister()
(root/'wave-tests.json').write_text(json.dumps(tests,indent=2,default=float),encoding='utf8')
print('PASS',flush=True)

