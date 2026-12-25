"""Independent check of the saved .blend, with no add-on imported or running."""
import bpy, sys, numpy as np, json, time, math
from pathlib import Path
from mathutils.bvhtree import BVHTree
from mathutils import Vector
base=Path(__file__).resolve().parents[1]
s=bpy.context.scene; o=s.objects; dg=bpy.context.evaluated_depsgraph_get(); t0=time.time()
rig=o['TL.Hand.R']; body=o['TL.Skin']; soft=o['TL.02 | Cushion']; arch=o['TL.01 | Arch'];water=o['TL.03 | Water']
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
step=int(args[0]) if args else 1
frames=range(1,313,step); report={}

def points(ob,ev=True):
    c=ob.evaluated_get(dg) if ev else ob;data=c.data;xyz=np.empty(len(data.vertices)*3,dtype='f');data.vertices.foreach_get('co',xyz);xyz=xyz.reshape(-1,3)
    if not ev:return xyz
    m=np.array(c.matrix_world,dtype='f');return xyz@m[:3,:3].T+m[:3,3]

def triangles(ob):
    d=ob.evaluated_get(dg).data;t=np.empty(len(d.loop_triangles)*3,np.int32);d.loop_triangles.foreach_get('vertices',t);return t.reshape(-1,3)

def build_tree(ob):
    return BVHTree.FromPolygons(points(ob).tolist(),triangles(ob).tolist(),all_triangles=True)

s.frame_set(52); dg.update()
w=np.array([sum(g.weight for g in v.groups) for v in body.data.vertices]);assert np.max(np.abs(w-1.))<1.e-5
assert set(g.name for g in body.vertex_groups)==set(b.name for b in rig.data.bones if b.use_deform)
report.update({'bones':len(rig.data.bones),'skin_vertices':len(w),'normalized_weights':int(np.sum(np.abs(w-1.)<1.e-5)),'max_weight_error':float(np.max(np.abs(w-1.)))})
a0=points(body);mv={}
for label in ('Index','Middle','Ring','Little','Thumb'):
    bone=rig.pose.bones[label+'.02.R'];orig=bone.rotation_euler.copy();bone.rotation_euler.x-=math.radians(14);dg.update()
    delta=np.linalg.norm(points(body)-a0,axis=1);bone.rotation_euler=orig;dg.update()
    mv[label]={'vertices_over_1mm':int((delta>1.).sum()),'max_mm':float(delta.max()),'restored_mm':float(np.max(np.abs(points(body)-a0)))}
    assert mv[label]['vertices_over_1mm']>400 and mv[label]['restored_mm']<.0001
report['individual_twists']=mv
print('rig',report,flush=True)
ids=[body]+sorted([i for i in o if i.name.startswith('TL.Nail.')],key=lambda a:a.name)
tris=[];k=0
for obj in ids:
    tris.append(triangles(obj)+k);k+=len(points(obj))
tri=np.vstack(tris);del tris
base_soft=points(soft,False)[:,2];base_water=points(water,False)[:,2];recs=[];hits={};allhits=0;cache={}
objs=[arch,soft]+[x for x in o if x.name.startswith(('03   Basin','03   Gold lip','03   Lagoon'))]
stat={x.name:[0,0,[]] for x in objs}

def overlap(p,ob):
    # Broad-phase bounds, then exact evaluated triangle/triangle BVH intersections.
    b=points(ob);bmin=b.min(0)-.001;bmax=b.max(0)+.001
    if np.any(bmax<p.min(0)) or np.any(bmin>p.max(0)): return [],None
    if ob!=soft and ob.name in cache: bt=cache[ob.name]
    else:
        bt=build_tree(ob)
        if ob!=soft:cache[ob.name]=bt
    subset=((p[:,2]<bmax[2]+.01)&(p[:,0]<bmax[0]+.01)&(p[:,0]>bmin[0]-.01)&(p[:,1]<bmax[1]+.01)&(p[:,1]>bmin[1]-.01))
    faces=tri[np.any(subset[tri],axis=1)]
    if not len(faces):return [],bt
    remap,inx=np.unique(faces.ravel(),return_inverse=True);pp=p[remap]
    ht=BVHTree.FromPolygons(pp.tolist(),inx.reshape(-1,3).tolist(),all_triangles=True)
    pairs=ht.overlap(bt)
    return ([] if not pairs else p[faces[[pair[0] for pair in pairs]]].reshape(-1,3)),bt

for f in frames:
    s.frame_set(f);dg.update();p=np.vstack([points(x) for x in ids]);tips=[]
    for n in ('Index','Middle','Ring','Little','Thumb'):
        tip=rig.matrix_world@rig.pose.bones[n+'.03.R'].tail;tips.append([round(float(x),4) for x in tip])
    dent=base_soft-points(soft)[:,2];wave=points(water)[:,2]-base_water
    rec={'f':f,'zmin':round(float(p[:,2].min()),3),'tips':tips,'dent':round(float(dent.max()),3),'waves':round(float(wave.max()-wave.min()),3),'wrist':[round(i,3) for i in rig.location],'angle':[round(math.degrees(rig.pose.bones[n+'.01.R'].rotation_euler.x),3) for n in ('Index','Middle','Ring','Little','Thumb')]}
    for ob in objs:
        if abs(p[:,0].mean()-ob.matrix_world.translation.x)>249:continue
        clash,tree=overlap(p,ob)
        if len(clash):
            x=clash.mean(axis=0);hits.setdefault(ob.name,[]).append([f,len(clash)//3,[round(float(v),2) for v in x]])
            if len(hits[ob.name])<=3:print('INTERSECTION',ob.name,hits[ob.name][-1],flush=True)
            allhits+=len(clash)//3
        if tree is not None and ob in (soft,arch):
            vals=[]
            for j,t in enumerate(tips):
                near=(p[:,0]-t[0])**2+(p[:,1]-t[1])**2+(p[:,2]-t[2])**2
                q=p[(near<16.**2)&(p[:,2]<t[2]+3)]
                if len(q):vals.append(round(float(min(tree.find_nearest(v)[3] for v in q[::4])),3))
                else:vals.append(None)
            rec['dist']=vals
    recs.append(rec)
    if f%60==0:print('frame',f,'t',round(time.time()-t0,1),flush=True)
report.update({'frames_checked':len(recs),'clashes':hits,'intersecting_triangle_pairs':allhits,'max_soft_press_mm':max(r['dent'] for r in recs),'wave_peak_to_trough_mm':max(r['waves'] for r in recs),'elapsed_s':round(time.time()-t0,3)})
for key in ('tips','angle'):
    a=np.array([r[key] for r in recs]);d=np.diff(a,axis=0)
    if key=='tips':d=np.linalg.norm(d,axis=2)
    for l,h in [(1,94),(113,199),(218,311)]:
        m=np.array([l<=r['f']<h for r in recs[:-1]]);ix=np.flatnonzero(m);idx=np.max(np.abs(d[m]),axis=1).argsort()[-5:]
        print(key,l,[(recs[ix[j]]['f'],np.round(d[m][j],1).tolist()) for j in idx])
print('results',report['frames_checked'],allhits,report['max_soft_press_mm'],report['wave_peak_to_trough_mm'],report['elapsed_s'])
for name,hits0 in hits.items():print(name,len(hits0),'frames',hits0[:3],hits0[-3:])
report['samples']=recs
(base/'review'/((args[1] if len(args)>1 else 'verify')+'.json')).write_text(json.dumps(report,indent=1),encoding='utf-8')
