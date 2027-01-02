"""Check the installed archive against actual Blender mesh readbacks. Write SI-derived logs."""
import bpy,sys,csv,json
from pathlib import Path
from collections import Counter
from dataclasses import replace
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.open_mainfile(filepath=str(root/'Mounted.blend'))
import touchlab_tissue as t
t.register()
from touchlab_tissue import mount as m,mount_lab as lab,palm,cushion as c
assert len(bpy.data.scenes)==22 and t.bl_info['version']==(1,26,0)
sim=c.solver(t.flow,t.fixed)
results=[]
log=[]
def main():
    for idx,s in enumerate(sorted(bpy.data.scenes,key=lambda s:s['tm_case'])):
        bpy.context.window.scene=s
        assert idx==s['tm_case']
        run=lab.solve(s,sim)[0]
        cfg=run.cfg
        roles=palm.objects(s)
        mesh=roles['gel'].data
        xyz=np.empty((len(mesh.vertices),3),'f')
        edges=Counter(tuple(sorted(e)) for p in mesh.polygons for e in p.edge_keys)
        assert set(edges.values())=={2}
        if not cfg.fruit:
            assert len(run.ring)==64
            seam=Counter(tuple(sorted(e)) for p in list(mesh.polygons)[:len(run.faces)] for e in p.edge_keys)
            assert sum(v==1 for v in seam.values())==len(run.ring)
        if cfg.task:assert len(roles['rig'].data.bones)==20
        readings=[]
        for frame in range(1,m.END+1):
            s.frame_set(frame)
            data=lab.state(s)
            r=run.at(frame)
            info=data['info']
            mesh.vertices.foreach_get('co',xyz.ravel())
            error=m.norm(xyz-data['xyz']).max()
            assert np.isfinite(xyz).all() and error<.00005,(idx,frame,error)
            local=xyz[:run.N]@run.axes/1000.-r['base']
            pin_err=m.norm((local-run.rest)[run.pin]).max()*1000.
            assert pin_err<.00005 and info['anchor']==0.
            a,b,d=local[run.faces.T]
            assert np.min((m.cross(b-a,d-a)*run.ref_norm).sum(1))>0,(idx,frame)
            lateral=m.norm(r['ft'])
            assert np.all(lateral<=cfg.friction*r['normal']+1.e-7)
            digits=np.bincount(run.digits[r['j']],r['normal'],minlength=6)
            sag=-(r['points']-run.rest)@run.axes[2]*1000.
            absolute=m.norm(r['points']-run.history[0]['points'])*1000
            row=dict(case=idx+1,title=m.title(idx),frame=frame,time_s=r['t'],mass_kg=cfg.mass,
                gravity=cfg.g,angle_deg=cfg.angle if not cfg.fruit else '',mu=cfg.friction,
                plate_y_mm=r['base'][1]*1000,hand_axis_mm=r['p'][0]*1000,drive=r['drive'],
                apex_sag_mm=sag[0] if not cfg.fruit else '',max_sag_mm=sag.max(),
                movement_from_equilibrium_mm=absolute.max(),max_deformation_mm=info['peak'],
                pin_displacement_mm=info['anchor'],mesh_pin_error_mm=pin_err,relative_peak_m_s=info['speed'],
                volume_error_pct=100*data['volume_error'],normal_N=info['normal'],friction_N=info['friction'],
                palm_N=digits[5],index_N=digits[0],middle_N=digits[1],ring_N=digits[2],
                little_N=digits[3],thumb_N=digits[4],nodes=len(r['i']),slipping=int(sum(r['slip'])))
            if not cfg.task:assert row['normal_N']==0
            if cfg.task and frame>=31:assert row['normal_N']>.05,(idx,frame,row['normal_N'])
            log.append(row)
            readings.append(row)
        def peak(key,start=0):return max(abs(x[key]) for x in readings[start:])
        record=dict(case=idx+1,title=m.title(idx),apex_sag_mm=readings[0]['apex_sag_mm'],
            peak_displacement_mm=peak('max_deformation_mm'),peak_dynamic_mm=peak('movement_from_equilibrium_mm'),
            peak_normal_N=peak('normal_N'),peak_friction_N=peak('friction_N'),
            grip_mean_N=np.mean([x['normal_N'] for x in readings[30:96]]),
            max_volume_error_pct=peak('volume_error_pct'),max_pin_mm=peak('pin_displacement_mm'),
            max_mesh_pin_error_mm=peak('mesh_pin_error_mm'))
        if not cfg.task:
            record['after_stop_mm']=peak('movement_from_equilibrium_mm',81)
            record['last_mm']=readings[-1]['movement_from_equilibrium_mm']
            assert record['after_stop_mm']>.2 and record['last_mm']<record['after_stop_mm']*.1
        if cfg.fruit:
            record['vertical_stroke_mm']=np.ptp([v['hand_axis_mm'] for v in readings])
        assert record['max_volume_error_pct']<1
        print(idx,m.title(idx),[round(v,4) for v in list(record.values())[3:9]],flush=True)
        results.append(record)
        s.frame_set(61)
        assert np.allclose(lab.state(s)['xyz'][:run.N],1000*(run.at(61)['points']+run.at(61)['base'])@run.axes.T)
        lab.clear()
    assert all(results[i+8]['peak_normal_N']>results[i+4]['peak_normal_N'] for i in range(4))
    assert results[21]['grip_mean_N']>results[20]['grip_mean_N']*2
    assert results[21]['vertical_stroke_mm']==results[20]['vertical_stroke_mm']
    # Vary one parameter at a time, without altering the timeline or posing geometry.
    def test(cfg):
        run=m.Run(m.Grip(sim.roots,sim.lengths,cfg.fruit),cfg)
        run.at(106)
        return dict(deflection_mm=max(m.norm(r['points']-run.rest).max()*1000 for r in run.history),
            normal_N=max(r['normal'].sum() for r in run.history),friction_N=max(m.norm(r['ft']).sum() for r in run.history))
    tests=dict(still_zero_g=test(replace(m.preset(1),g=0.,amplitude=0.)),
        no_hand_contact=test(replace(m.preset(8),offset=.09)),
        no_friction=test(replace(m.preset(21),friction=0.)))
    assert tests['still_zero_g']['deflection_mm']<1.e-6
    assert tests['no_hand_contact']['normal_N']==tests['no_friction']['friction_N']==0
    s=bpy.context.scene
    s['tm_friction']=0.
    s.frame_set(65)
    assert lab.state(s)['info']['friction']==0
    s['tm_friction']=.62
    bpy.context.view_layer.update()
    assert lab.state(s)['info']['friction']>0
    with (root/'Mounted.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(log[0]))
        w.writeheader()
        for row in log:w.writerow({k:round(v,8) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    (root/'mounted-tests.json').write_text(json.dumps(dict(samples=len(log),cases=results,controls=tests),
        indent=2,ensure_ascii=False,default=float),encoding='utf8')
    print('PASS',len(log),tests)
main()
t.unregister()

