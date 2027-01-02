"""Compare live Tissue ball deformation, hand clearance and mesh crossings.

blender -b --factory-startup --disable-autoexec --python-exit-code 9 \
 --python tests/dome_contact.py -- PARENT --report metrics.json
PARENT contains the installed or unpacked touchlab_tissue package.
The default project is interaction/Jelly-Dome.blend. All units are mm.
Distances are minima from evaluated hand vertices to evaluated ball faces.
The collision test separately compares ALL triangles, including edge crossings.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

def verts(mesh):
    p=np.empty((len(mesh.vertices),3),'f')
    mesh.vertices.foreach_get('co',p.ravel())
    assert np.isfinite(p).all()
    return p.astype(float)

def triangles(mesh):
    mesh.calc_loop_triangles()
    t=np.empty((len(mesh.loop_triangles),3),'i')
    mesh.loop_triangles.foreach_get('vertices',t.ravel())
    return t

def volume(p,t):
    a,b,c=p[t].transpose(1,0,2)
    return abs(np.einsum('ij,ij->',a,np.cross(b,c)))/6.

def distance(points,tree,center,rmax):
    # Every point outside the bounding sphere by more than the current
    # best clearance can be culled without changing the vertex minimum.
    radii=np.linalg.norm(points-center,axis=1)
    best=tree.find_nearest(points[radii.argmin()])[3]
    for p in points[radii<rmax+best]:
        d=tree.find_nearest(p,best)[3]
        if d is not None:best=min(best,d)
    return float(best)

def sample(f,v,frame):
    dg=bpy.context.evaluated_depsgraph_get()
    ball=v.o['ball'].evaluated_get(dg)
    hand=v.o['hand'].evaluated_get(dg)
    assert np.allclose(ball.matrix_world.to_scale(),[1.,1.,1.],atol=1.e-5)
    M=np.asarray(ball.matrix_world.inverted()@hand.matrix_world)
    p=verts(hand.data)@M[:3,:3].T+M[:3,3];h=triangles(hand.data)
    q=verts(ball.data);t=triangles(ball.data)
    rest=f.BALL_REST.copy()
    fixed=rest[:,2]<=f.RADIUS
    rest[fixed,2]=f.RADIUS
    base_error=float(np.linalg.norm(q[fixed]-rest[fixed],axis=1).max())
    assert base_error<1.e-5
    assert np.max(np.abs(M))<2000. and np.linalg.norm(ball.matrix_world.translation)<1e-6
    assert np.isfinite(q).all() and q[:,2].min()>=f.RADIUS-.001
    assert q.shape==rest.shape
    parts=[np.arange(len(v.palm))]+[a[9] for a in v.parts]
    assert sum(map(len,parts))==len(p)
    owner=np.empty(len(p),'i')
    for i,ids in enumerate(parts):owner[ids]=i
    tree=BVHTree.FromPolygons(q.tolist(),t.tolist(),all_triangles=True)
    crossings=[]
    if not ((p.max(0)<q.min(0)).any() or (q.max(0)<p.min(0)).any()):
        handtree=BVHTree.FromPolygons(p.tolist(),h.tolist(),all_triangles=True)
        crossings=handtree.overlap(tree)
    center=np.array([0.,0.,f.RADIUS])
    rmax=np.linalg.norm(q-center,axis=1).max()
    distances=[distance(p[part],tree,center,rmax) for part in parts]
    hits=np.zeros(6,dtype=int);penetration=0.
    if crossings:
        hit=h[np.array(crossings)[:,0]]
        hits=np.bincount(owner[hit[:,0]],minlength=6)
        for i in np.unique(hit):
            pos,normal,_,dist=tree.find_nearest(p[i])
            if np.dot(p[i]-pos,normal)<0:penetration=max(penetration,dist)
    dz=rest[:,2]-q[:,2]
    cap=f.CAP;xyrest=rest[:,:2];xy=q[:,:2]
    # Subtract the vertical compression of the whole ellipsoid to isolate
    # local contact from the motion of its core. The equator diagnostic
    # uses coordinates from the uncompressed ball, independently of this fit.
    h=((rest[:,2]-f.RADIUS)/f.RADIUS)**2
    local=dz-v.soft.dome_reference*h*(3.*h-2.)
    peak=cap[np.argmax(local[cap])]
    ring=np.abs(rest[:,2]-f.RADIUS)<1.5
    rim=np.linalg.norm(xy[ring],axis=1)-np.linalg.norm(xyrest[ring],axis=1)
    sideways=xy-xyrest*np.array([v.soft.radial,v.soft.radial])
    press=np.maximum(local[cap],0.)
    centre=np.average(xy[cap],axis=0,weights=press) if press.sum()>.01 else None
    # Volume metric is relative to the same triangulation at rest.
    vol=volume(q,t);rest_vol=volume(rest,t)
    palm=(v.o['rig'].matrix_world@v.o['rig'].pose.bones['Palm.R'].head)
    err=abs(v.total-v.h.sum()-v.wrap.sum()-v.out-v.held.sum()-v.basin-v.jet.volume)/1000.
    assert err<1.e-6
    return dict(frame=frame,base_error=base_error,side_motion=v.soft.dome_motion,gaps=distances,overlaps=len(crossings),parts_crossed=hits.tolist(),
       penetration_mm=penetration,peak_mm=dz.max(),global_mm=v.soft.squash,
       local_mm=local[peak],shoulder_mm=-local[cap].min(),mean_rim_expansion=rim.mean(),
       shear_mm=float(np.linalg.norm(sideways[cap],axis=1).max()),
       ball_origin=list(ball.matrix_world.translation),wrist=list(v.o['wrist'].location),palm=list(palm),
       peak_xy=xy[peak].tolist(),centre_xy=None if centre is None else centre.tolist(),
       finger_load=np.asarray(v.squeeze).tolist(),palm_load=v.palm_press,
       fixed_calls=v.fixed_calls,reported_contacts=v.touch_count,
       volume_ml=vol/1000.,volume_change_pct=100.*(vol/rest_vol-1.),liquid_error_ml=err)

def main():
    cfg=argparse.ArgumentParser()
    cfg.add_argument('parent',type=Path)
    cfg.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]/'interaction/Jelly-Dome.blend')
    cfg.add_argument('--report',type=Path,required=True)
    cfg.add_argument('--measure-only',action='store_true')
    cfg.add_argument('--jelly',type=float,default=.32)
    args=cfg.parse_args(sys.argv[sys.argv.index('--')+1:])
    assert bpy.app.background and not bpy.data.filepath
    sys.path.insert(0,str(args.parent.resolve()))
    sys.dont_write_bytecode=True
    import touchlab_tissue as tt
    assert Path(tt.__file__).resolve().parent.parent==args.parent.resolve()
    bpy.ops.wm.open_mainfile(filepath=str(args.project.resolve()),load_ui=False,use_scripts=False)
    tt.register()
    try:
        s=next(s for s in bpy.data.scenes if s.get('trio_id')==1)
        bpy.context.window.scene=s;s.frame_set(1)
        s['tissue_jelly']=float(args.jelly);s.update_tag()
        f=tt.flow;f.reset(s)
        rows=[]
        report=dict(jelly=args.jelly,tissue=tt.bl_info['version'],flow=f.bl_info['version'],
                    sources={a.name:hashlib.sha256(a.read_bytes()).hexdigest() for a in Path(tt.__file__).parent.glob('*.py')},
                    project_sha256=hashlib.sha256(args.project.read_bytes()).hexdigest(),
                    parts=['Palm',*f.NAMES],frames=rows)
        for frame in range(1,145):
            s.frame_set(frame);bpy.context.view_layer.update()
            v=f.tick(s)
            assert v and not f._errors and not tt.fixed._error and v.frame==frame
            bpy.context.view_layer.update()
            row=sample(f,v,frame);rows.append(row)
            if frame%12==0 or row['overlaps']:
                print('frame',frame,'gap',np.round(row['gaps'],2).tolist(),'pairs',row['overlaps'],
                      'peak/global/local',*[round(row[key],2) for key in ('peak_mm','global_mm','local_mm')],flush=True)
                args.report.write_text(json.dumps(report,indent=1,default=float),encoding='utf8')
        total=sum(r['overlaps'] for r in rows);worst=max(rows,key=lambda r:r['peak_mm'])
        print('pairs',total,'peak',worst,flush=True)
        if not args.measure_only:
            assert max(abs(r["volume_change_pct"]) for r in rows)<.5
            assert total==0,'hand/ball triangle overlap'
            assert max(r['fixed_calls'] for r in rows)>0
            assert any(min(r['gaps'])<1. for r in rows)
            assert worst['local_mm']>.5
            # During the broad palm press, check both palm and main fingers.
            for row in rows[71:108]:
                assert max(row['gaps'][:5]) < 1., (row['frame'],row['gaps'])
            assert min(row['gaps'][5] for row in rows[71:108])<1.
    finally:
        tt.unregister()

if __name__=='__main__':main()
