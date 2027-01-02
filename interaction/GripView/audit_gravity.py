import bpy,sys,json,csv
from dataclasses import replace
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as t
t.register()
from touchlab_tissue import gravity as g,gravity_lab as lab,flow,fixed,palm,cushion
from touchlab_tissue.gravity import norm
bpy.ops.wm.open_mainfile(filepath=str(root/'Gravity.blend'))
sim=cushion.solver(flow,fixed)
results=[]
rows=[]
contacts=[]
def classify(run):
    tail=run.history[-31:]
    support=all(r['normal'][:16].sum()>.001 and r['normal'][16]==0 for r in tail)
    speed=max(float(norm(r['v'])) for r in tail)
    drift=max(float(norm(r['x']-tail[-1]['x'])) for r in tail)*1000
    force=max(float(norm(r['net'])) for r in tail)
    held=support and speed<.002 and drift<.5 and force<.03
    fell=run.lost is not None and run.hit is not None and all(r['normal'][:16].sum()==0 for r in tail)
    return dict(outcome='抓稳' if held else '滑落' if fell else '未稳定',tail_speed=speed,tail_drift_mm=drift,tail_imbalance_N=force)
for s in bpy.data.scenes:
    bpy.context.window.scene=s
    objects=palm.objects(s)
    run=lab.solve(s,sim)[0]
    cfg=run.cfg
    errors=[]
    for f in range(1,122):
        s.frame_set(f)
        item=lab.state(s)
        r=run.at(f)
        assert np.max(abs(flow.getpts(objects['gel'].data)-item['xyz']))<1.e-4
        assert not objects['gel'].data.shape_keys
        info=item['info']
        errors.append(abs(item['volume_error']))
        n=r['normal']
        force=r['fn']+r['ft']
        support=force[:16].sum(0)@run.up
        loads=n[:15].reshape(5,3).sum(1)
        assert (n[r['delta']<=0]==0).all() and np.isfinite(item['xyz']).all()
        assert max(abs((r['ft']*r['fn']).sum(1)))<1.e-7
        assert np.max(abs(norm(np.diff(r['chain'],axis=1))-run.model.lengths))<1.e-7
        row=[s.name,f,r['time'],cfg.angle,cfg.mass,cfg.g,cfg.mu,cfg.stiffness,r['grip'],info['status'],
             *list(run.rot@r['x']*1000),info['drop'],info['speed'],info['normal'],info['friction'],support,
             n[15],n[16],*list(loads),len(info['contacts']),sum(h['slip'] for h in info['contacts']),item['volume_error']]
        rows.append(row)
        for h in info['contacts']:
            contacts.append([s.name,f,r['time'],h['segment'],int(h['slip']),*h['pos'],*h['fn'],*h['ft']])
    other=g.Run(run.model,cfg,32)
    last=other.at(121)
    summary=classify(run)
    assert summary['outcome']==classify(other)['outcome'] and summary['outcome']!='未稳定'
    assert run.maxratio<1.e-8 and run.maxres<1.e-8
    if run.hit:
        assert abs(run.lost-other.lost)<.008
        free=[r for r in run.history if run.lost<r['time']<run.hit and r['normal'].sum()==0]
        assert len(free)>=3 and max(norm(r['net']/cfg.mass+run.up*cfg.g) for r in free)<1.e-8
    result=dict(name=s.name,angle=cfg.angle,mass_kg=cfg.mass,gravity=cfg.g,mu=cfg.mu,grip_N=cfg.grip,
        **summary,drop_mm=info['drop'],normal_N=info['normal'],friction_N=info['friction'],vertical_N=support,
        release=g.RELEASE,lost_s=run.lost,floor_s=run.hit,lost_s_half_step=other.lost,
        peak_normal_N=run.peak,peak_drop_mm=max(-p['x']@run.up*1000 for p in run.history),
        max_force_residual_N=run.maxres,max_friction_excess_N=run.maxratio,max_mesh_vol_error=max(errors),
        half_step_drop_mm=-last['x']@other.up*1000)
    print(result,flush=True)
    results.append(result)
    saved=item['xyz'].copy()
    s.frame_set(28)
    s.frame_set(121)
    assert np.array_equal(saved,lab.state(s)['xyz'])
assert [a['outcome'] for a in results].count('抓稳')==5
s=bpy.data.scenes[2]
bpy.context.window.scene=s
s.frame_set(101)
def change(key,value):
    s[key]=float(value)
    s.update_tag()
    bpy.context.view_layer.update()
    d=lab.state(s)
    assert np.max(abs(flow.getpts(palm.objects(s)['gel'].data)-d['xyz']))<.0001
    return d['info']
assert change('tg_mu',.85)['status']=='平衡'
assert change('tg_mu',.37)['status']=='落台'
assert change('tg_angle',0.)['status']=='平衡'
assert change('tg_angle',180.)['status']=='落台'
assert change('tg_grip',38.)['status']=='平衡'
assert change('tg_grip',16.)['status']=='落台'
controls={}
for k,kwargs in [('frictionless',dict(mu=0.)),('zero_g',dict(g=0.)),('zero_grip',dict(grip=0.))]:
    run=g.Run(run.model,replace(g.Settings(),**kwargs))
    end=run.at(121)
    controls[k]=dict(**classify(run),lost=run.lost,hit=run.hit,drop_mm=-end['x']@run.up*1000)
    if k=='frictionless':assert all(not r['ft'][:16].any() for r in run.history)
print('controls',controls,flush=True)
def write(path,cols,lines):
    with (root/path).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(cols)
        w.writerows(lines)
write('Gravity.csv','试验,帧,秒,朝向度,质量kg,重力加速度,静摩擦系数,刚度N每米,握力指令N,状态,X毫米,Y毫米,Z毫米,下坠毫米,速度m每秒,手法向力总量N,手摩擦力总量N,手竖直支撑N,掌力N,地面力N,食指N,中指N,无名指N,小指N,拇指N,接触数,滑动数,相对体积误差'.split(','),rows)
write('Contacts.csv','试验,帧,秒,指节序号,是否滑动,X毫米,Y毫米,Z毫米,法向X牛,法向Y牛,法向Z牛,摩擦X牛,摩擦Y牛,摩擦Z牛'.split(','),contacts)
(root/'Gravity.json').write_text(json.dumps(dict(results=results,controls=controls),ensure_ascii=False,indent=2),encoding='utf8')
t.unregister()
print('PASS',len(rows),len(contacts))

