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
from dataclasses import replace
from touchlab_tissue import gravity_lab as g
for index,frame in [(5,32),(18,77),(19,77),(21,49),(22,56)]:
    cfg=m.preset(index-1)
    for name,sub,cfg2 in [('baseline',8,cfg),('twice',16,cfg),('no_mu',8,replace(cfg,friction=0.)),('loosen',8,replace(cfg,grip=.85)),('withdraw',8,replace(cfg,offset=.01))]:
        run=m.Run(m.Grip(sim.roots,sim.lengths,cfg2.fruit),cfg2,sub)
        r=run.at(frame)
        x=r['points']*1000
        h=g.hand_mesh(sim,run,r)+(r['p']-r['base'])*1000.
        faces=run.faces.tolist()
        if not cfg.fruit:
            ring=run.ring.tolist()
            faces.extend([[ring[0],ring[k+1],ring[k]] for k in range(1,len(ring)-1)])
        dp=classify(x,h,faces,cfg.fruit)
        print('TEST',index,frame,name,round(dp.max(),3),int(parts[dp.argmax()]),round(r['normal'].sum(),3),flush=True)
        if name=='baseline':
            # Examine whether distal capsule is fully buried, independent of the skin mesh.
            tree=BVHTree.FromPolygons(x.tolist(),faces,all_triangles=True)
            worst=dp.argmax()
            hit=tree.find_nearest(h[worst])
            n=parts[worst]
            a,b=run.model.edges(r['chain']+r['p']-r['base'])
            a*=1000;b*=1000
            depth=[]
            for pt in (a[n],(a[n]+b[n])*.5,b[n]):
                depth.append(round(tree.find_nearest(pt)[3],2) if inside(tree,pt.tolist(),directions[0]) else -round(tree.find_nearest(pt)[3],2))
            print('DEEP',index,'vertex',h[worst].round(2),'surface',np.round(hit[0],2),'tri',hit[2],'axis',depth,'rad',round(run.pads[n]*1000,2))
            print('LENGTH',m.norm(run.rest[run.faces[:,0]]-run.rest[run.faces[:,1]]).mean()*1e3)
            if n in (9,10,11):
                obj=palm.objects(next(s for s in bpy.data.scenes if s['tm_case']==index-1))['hand'].data
                obj.calc_loop_triangles()
                F=np.empty((len(obj.loop_triangles),3),np.int32)
                obj.loop_triangles.foreach_get('vertices',F.ravel())
                F=F[(parts[F[:,0]]//3)==3]
                np.savez_compressed(out/('slice%02d.npz'%index),hand=h,faces=F,tissue=x,tri=faces,point=h[worst],nearest=np.array(hit[0]),axis=a[9:12],tip=b[9:12],segment=n)
t.unregister()

