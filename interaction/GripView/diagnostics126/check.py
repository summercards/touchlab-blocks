"""TouchLab 1.26: read-only test on the actual hand and tissue meshes.
Run from GripView in Blender 4.5 using -b --factory-startup --python-exit-code 1 -P diagnostics126/check.py -- 5 22
"""
import sys, os, json, time, csv, bpy, numpy as np
from mathutils.bvhtree import BVHTree
from mathutils import Vector
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.open_mainfile(filepath=str(root/'Mounted.blend'))
import touchlab_tissue as t
t.register()
from touchlab_tissue import mount as m, mount_lab as lab,palm,cushion as c
assert t.bl_info['version']==(1,26,0)
sim=c.solver(t.flow,t.fixed)
start,end=map(int,sys.argv[sys.argv.index('--')+1:][:2])
parts=np.full(len(sim.hand),15,int)
for i,layer in enumerate(sim.layers):
    for j,seg in enumerate(layer):parts[seg[9]]=i*3+j
directions=[Vector(v).normalized() for v in [(.08714,.19825,1.),(-1.,.04731,.1835),(.1553,-.9972,-.3096)]]
def inside(tree,p,d):
    _,n,_,_=tree.ray_cast(p,d)
    return n is not None and n.dot(d)>0.
def classify(points,hand,faces,fruit):
    tree=BVHTree.FromPolygons(points.tolist(),faces,all_triangles=True)
    ids=np.flatnonzero(((hand>=points.min(0))&(hand<=points.max(0))).all(1))
    dp=np.zeros(len(hand))
    d=directions[0]
    for ix,p in zip(ids,hand[ids].tolist()):
        if inside(tree,p,d):dp[ix]=tree.find_nearest(p)[3]
    # Recheck the deepest sample in two other directions to reject grazing rays.
    while dp.max()>1.e-4:
        worst=np.argmax(dp)
        if all(inside(tree,hand[worst],v) for v in directions[1:]):break
        dp[worst]=0.
    return dp
def get(o):
    arr=np.empty((len(o.data.vertices),3),'f')
    o.data.vertices.foreach_get('co',arr.ravel())
    assert np.allclose(o.matrix_world,np.eye(4))
    return arr
def entry(index):
    s=next(s for s in bpy.data.scenes if s.get('tm_case')==index-1)
    bpy.context.window.scene=s
    roles=palm.objects(s)
    run=lab.solve(s,sim)[0]
    fruit=run.cfg.fruit
    faces=run.faces.tolist()
    if not fruit:
        # Close only the soft body with a planar disk, leaving out the rigid plate.
        ring=run.ring.tolist()
        faces.extend([[ring[0],ring[k+1],ring[k]] for k in range(1,len(ring)-1)])
    assert np.array_equal(np.array([p.vertices[:] for p in list(roles['gel'].data.polygons)[:len(run.faces)]]),run.faces)
    assert not roles['hand'].modifiers and not roles['gel'].modifiers
    rows=[]
    for frame in range(1,107):
        s.frame_set(frame)
        r=run.at(frame)
        h=get(roles['hand'])@run.axes-r['base']*1000.
        x=get(roles['gel'])[:run.N]@run.axes-r['base']*1000.
        assert np.max(abs(x-r['points']*1000.))<.00006
        dp=classify(x,h,faces,fruit)
        d=np.zeros(16)
        np.maximum.at(d,parts,dp)
        i=dp.argmax()
        a,b=run.model.edges(r['chain']+r['p']-r['base'])
        z=-run.model.center[2]-.004*r['q'].mean()
        pads=np.array([[-.019,-.022,z],[0.,-.026,z],[.019,-.022,z]])+r['p']-r['base']
        a=np.vstack([a,pads])*1000
        b=np.vstack([b,pads+[0.,.046,0.]])*1000
        delta=x[r['i']]-a[r['j']]
        ab=(b-a)[r['j']]
        gap=m.norm(delta-ab*np.clip((delta*ab).sum(1)/(ab*ab).sum(1),0.,1.)[:,None])-run.pads[r['j']]*1000.
        zone=parts[i]
        w=(r['j']==zone if zone<15 else r['j']>=15)
        plate_depth=0 if fruit else max(0.,-h[(abs(h[:,:2])<89).all(1),2].min(initial=0.))
        rows.append([index,frame,round(float(dp.max()),4),int(zone),i,int((dp>1).sum()),int((dp>3).sum()),round(float(plate_depth),4),
                     round(float(-gap.min(initial=0.)),4),round(float(-gap[w].min(initial=0.)),4),round(float(r['normal'][w].sum()),4),
                     *np.round(d,4).tolist()])
    with (out/('%02d.csv'%index)).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case','frame','max_mm','segment','vertex','over_1','over_3','plate_mm','capsule_mm','segment_capsule_mm','segment_N']+['seg%d'%a for a in range(16)])
        writer.writerows(rows)
    print('PEAK',max(rows,key=lambda r:r[2])[:11],flush=True)
    lab.clear()
for i in range(start,end+1):
    entry(i)
t.unregister()

