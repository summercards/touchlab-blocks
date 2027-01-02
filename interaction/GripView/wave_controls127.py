"""Isolate axial/bending response using the installed zip, with no edits to it."""
from pathlib import Path
from dataclasses import replace
import hashlib,json,sys,numpy as np
root=Path(__file__).resolve().parent
archive=root/'touchlab_tissue.zip'
sys.path.insert(0,str(archive))
import touchlab_tissue as tissue
tissue.register()
from touchlab_tissue import mount as m,cushion

class Uncoupled(m.Run):
    """Keep the local contact, gravity and volume solve but disconnect external slice loading."""
    def advance(self,acc):
        self.external.fill(0.)
        super().advance(acc)

def measure(cfg,cls=m.Run):
    run=cls(m.Grip(sim.roots,sim.lengths,True),cfg)
    rows=[run.at(i) for i in range(1,107)]
    X=np.stack([r['points'] for r in rows])*1000.
    normal=[float(r['normal'].sum()) for r in rows]
    info=dict(peak_contact_N=max(normal),first_peak_frame=int(np.argmax(normal[:45]))+1)
    for tag,sign in [('upper',-1),('lower',1)]:
        axial=sign*run.rest[:,0]*1000
        mask=(axial>=118)&(axial<=138)&~run.pin
        pts=X[:,mask]
        P=pts-pts.mean(1,keepdims=True)
        shape=np.sqrt(np.mean(np.sum((P-P[0])**2,axis=-1),axis=1))
        U,_,V=np.linalg.svd(P.transpose(0,2,1)@P[0])
        rot=U@V
        assert np.min(np.linalg.det(rot))>0
        nonrigid=np.sqrt(np.mean(np.sum((P@rot-P[0])**2,axis=-1),axis=1))
        rings=pts.reshape(len(pts),-1,run.n,3)
        widths=2*m.norm(rings-rings.mean(2,keepdims=True)).mean(2)
        info[tag]=dict(max_direct_load_N=max(float(r['normal'][mask[r['i']]].sum()) for r in rows),
                       relative_mm=float(max(shape)),rigid_aligned_mm=float(max(nonrigid)),
                       peak_width_change_mm=float(np.max(abs(widths-widths[0]))),
                       first_shape_peak_frame=int(np.argmax(shape[:45]))+1)
    return info

try:
    sim=cushion.solver(tissue.flow,tissue.fixed)
    report={'package_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    cfg=m.preset(21)
    for title,settings,engine in [('light',m.preset(20),m.Run),('firm',cfg,m.Run),
          ('disconnected',cfg,Uncoupled),('retracted',replace(cfg,offset=.09,grip=0.),m.Run),
          ('slow',replace(cfg,wave_speed=.9),m.Run),('fast',replace(cfg,wave_speed=2.),m.Run)]:
        report[title]=measure(settings,engine)
        print(title,report[title],flush=True)
    for end in ('upper','lower'):
        assert report['firm'][end]['max_direct_load_N']==0.
        assert report['firm'][end]['rigid_aligned_mm']>report['disconnected'][end]['rigid_aligned_mm']
        assert report['firm'][end]['rigid_aligned_mm']>report['light'][end]['rigid_aligned_mm']
    assert report['retracted']['peak_contact_N']==0.
    (root/'wave-controls127.json').write_text(json.dumps(report,indent=2),encoding='utf8')
finally:
    tissue.unregister()
