"""Offline resolution comparison for Tissue 1.27. The installed grid and .blend stay unchanged.
Run with Blender 4.5 -b --factory-startup --python-exit-code 1 -P mesh_sweep127.py.
"""
from pathlib import Path
import sys,inspect,numpy as np,time,json,hashlib
from mathutils import Vector
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
archive=root/'touchlab_tissue.zip'
sys.path.insert(0,str(archive))
import audit_contact127 as audit,touchlab_tissue as t
from touchlab_tissue import mount as m,cushion
frames=[33,40,45,56,67,71,78,83]
directions=[Vector(v).normalized() for v in ((.08714,.19825,1.),(-1.,.04731,.1835),(.1553,-.9972,-.3096))]
original=m.grid
source=inspect.getsource(original)
declaration='(97,64) if fruit else (32,128)'
assert source.count(declaration)==1

def evaluate(case,factor):
    # In this isolated process, change just the grid dimensions. All other
    # parameters including hand density, filtering and integration stay fixed.
    dims=f'({int(96*factor)+1},{int(64*factor)}) if fruit else ({int(32*factor)},{int(128*factor)})'
    ns=vars(m).copy()
    exec(source.replace(declaration,dims),ns)
    m.grid=ns['grid']
    cfg=m.preset(case-1)
    run=m.Run(m.Grip(sim.roots,sim.lengths,cfg.fruit),cfg)
    faces=run.faces.tolist()
    if not cfg.fruit:
        ring=run.ring.tolist()
        faces.extend([[ring[0], ring[k+1], ring[k]] for k in range(1, len(ring)-1)])
    edges=np.unique(audit.edges(run.faces),axis=0)
    length=m.norm(run.rest[edges[:,0]]-run.rest[edges[:,1]])*1000.
    start=time.perf_counter()
    run.at(106)
    ms=(time.perf_counter()-start)*1000/105
    depths=[]
    for frame in frames:
        r=run.at(frame)
        h,ids=run.skin.sample(r['chain'],False)
        h+=r['p']-r['base']
        dp,seg=audit.depths(1000*r['points'],1000*h,faces,run.skin.seg[ids],directions)
        depths.append(float(max(seg)))
    data=dict(case=case,resolution_factor=factor,triangles=len(run.faces),
              median_mm=float(np.median(length)),p95_mm=float(np.percentile(length,95)),
              sampled_depth_mm=depths,peak_sampled_mm=max(depths),mean_step_ms=ms,
              full_peak_N=max(float(r['normal'].sum()) for r in run.history),
              max_vol_error_pct=max(abs(m.volume(r['points'],run.faces)/run.V-1.)*100 for r in run.history))
    return data

t.register()
try:
    sim=cushion.solver(t.flow,t.fixed)
    report={'package_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
            'sampled_depth_frames':frames,'force_frames':106,'results':[]}
    for case in (22,20):
        previous=None
        for factor in (.5,.75,1.,1.25,1.5,1.75,2.):
            d=evaluate(case,factor)
            if previous:
                d['peak_change_pct']=(d['full_peak_N']/previous['full_peak_N']-1)*100.
            previous=d
            report['results'].append(d)
            print(case,d['triangles'],'%.3f mm, %.3f N, %.1f ms'%(d['peak_sampled_mm'],d['full_peak_N'],d['mean_step_ms']),flush=True)
    (root/'mesh-sweep127.json').write_text(json.dumps(report,indent=2),encoding='utf8')
finally:
    m.grid=original
    t.unregister()
