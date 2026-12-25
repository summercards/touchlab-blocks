from pathlib import Path
import bpy,sys,importlib.util,numpy as np,hashlib,json
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1];src=root/'touchlab_gray.py';rev=root/'review';ctx=bpy.context;s=ctx.scene;o=s.objects
assert bpy.app.background and s.get('tl_gray_v23') and bpy.data.texts[src.name].as_string().strip()==src.read_text('utf8').strip()
spec=importlib.util.spec_from_file_location('touchlab_gray',src);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.register()
w=o[m.SKIN];rig=o[m.RIG];fruit=o[m.FRUIT];soft=o[m.SOFT];water=o[m.WATER];plate=o[m.HARD];dg=ctx.evaluated_depsgraph_get()
assert not rig.animation_data and all(not ob.data.shape_keys.animation_data for ob in (w,soft,water)) and len(bpy.data.actions)==4
assert all(ob.animation_data.action_slot for ob in (w,fruit,s.camera,s.camera.data))
assert not any(ob.data.materials[:] for ob in o if ob.type=='MESH')

def xyz(ob):
    ob=ob.evaluated_get(dg);mat=np.array(ob.matrix_world);return m.mesh_points(ob.data)@mat[:3,:3].T+mat[:3,3]
def tris(ob):
    data=ob.evaluated_get(dg).data;arr=np.empty((len(data.loop_triangles),3),np.int32);data.loop_triangles.foreach_get('vertices',arr.ravel());return arr

def tree(p,t):return BVHTree.FromPolygons(p.tolist(),t.tolist(),all_triangles=True)
cache={};issues=[];track=[];quick='--quick' in sys.argv
obs=[w]+[o['TL.Nail.'+key] for key in m.DIGITS];off=0;arrays=[]
for ob in obs:arrays.append(tris(ob)+off);off+=len(xyz(ob))
hand=np.vstack(arrays)
for f in range(1,721):
    s.frame_set(f);ctx.view_layer.update();ctx.view_layer.update();assert not m._error,m._error
    v=m._live;st=v.station;expected=3 if f<193 else 0 if f<337 else 1 if f<481 else 2
    assert st==expected,(f,st,expected)
    index=v.parts[0][9];skin=xyz(w);p=skin[index];q=p[p[:,2].argmin()];rel=q-np.array(o[m.NAMES[st]].location)
    wave=float(np.ptp(xyz(water)[:,2]-m.mesh_points(water.data)[:,2])) if st==2 else 0.
    record=dict(frame=f,station=st,hits=int(v.hits),bands=int(v.bands),gaps=np.round(v.finger_gap,3).tolist(),tip=rel.round(3).tolist(),lift=round(v.lift,3),dent=round(v.dent,3),drag=round(v.drag,2),wave=round(wave,3),grip=float(w['grip']))
    if st==3:
        record['carry_error']=round(float(np.linalg.norm(np.array(w.location)-np.array(fruit.location)-[-80.,-35.2,119.])),4);record['banana']=list(fruit.location)
        mat=np.array(s.camera.matrix_world.inverted());a=xyz(fruit)@mat[:3,:3].T+mat[:3,3];record['camY']=np.round(np.array([a[:,1].min(),a[:,1].max()])/(s.camera.data.ortho_scale*9/16)+.5,3).tolist()
    track.append(record)
    if quick:continue
    pts=np.vstack([skin]+[xyz(x) for x in obs[1:]])
    assert np.isfinite(pts).all()
    for ob in [[plate],[soft,o['02   Porcelain cradle']],[o['03   Gold lip'],o['03   Basin'],o['03   Lagoon']],[fruit]][st]:
        if ob.name not in cache or ob==soft:
            b=xyz(ob)-np.array(ob.location);cache[ob.name]=(tree(b,tris(ob)),b.min(0)-.001,b.max(0)+.001)
        target,lo,hi=cache[ob.name];a=pts-np.array(ob.location);faces=hand
        for ax in (2,1,0):
            z=a[faces,ax];faces=faces[(z>=lo[ax]).any(1)&(z<=hi[ax]).any(1)]
            if not len(faces):break
        if len(faces):
            ids,inx=np.unique(faces.ravel(),return_inverse=True);pairs=tree(a[ids],inx.reshape(-1,3)).overlap(target)
            if pairs:issues.append([f,ob.name,len(pairs),a[faces[[i for i,j in pairs]]].reshape(-1,3).mean(0).round(2).tolist()])
    if f%120==0:print('tested',f,'overlaps',len(issues),flush=True)
print('intersections',len(issues),issues[:8]);print('carry errors',max(r['carry_error'] for r in track[43:157]),'bands',min(r['bands'] for r in track[43:157]),'visible',min(r['camY'][0] for r in track[:192]),max(r['camY'][1] for r in track[:192]))
for a,b in [(210,326),(355,452),(465,470),(495,543),(575,625),(656,700)]:
    rows=track[a-1:b];print(a,b,'hits',np.unique([r['hits'] for r in rows],return_counts=True),'heights',np.ptp([r['tip'][2] for r in rows]),'max dent/drag/wave/lift', [max(r[k] for r in rows) for k in ('dent','drag','wave','lift')]);print('exceptions',[(r['frame'],r['gaps']) for r in rows if r['hits']!= (1 if a<550 else (2 if a<636 else 4))][:10])
report={'sha':hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest(),'plugin':hashlib.sha256(src.read_bytes()).hexdigest(),'frames':len(track),'triangles_tested':not quick,'intersections':issues,'track':track}
(rev/('reel_motion.json' if quick else 'reel_checked.json')).write_text(json.dumps(report),'utf8');m.unregister()
