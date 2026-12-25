"""Inspect the *evaluated* mesh, including all five nail shells; never render or bake."""
import sys,bpy,importlib.util,math,json,hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1];src=root/'touchlab_fit.py'
assert bpy.app.background
ctx=bpy.context;s=ctx.scene;o=s.objects;update=ctx.view_layer.update;dg=ctx.evaluated_depsgraph_get()
name='touchlab_fit';spec=importlib.util.spec_from_file_location(name,src);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
assert s.get(m.MARK) and not s.get('tl_live_v2')
assert bpy.data.texts[src.name].as_string().strip()==src.read_text('utf8').strip()
w=o[m.SKIN];rig=o[m.RIG];it=o[m.FRUIT];act=w.animation_data.action
assert len(bpy.data.actions)==1 and w.animation_data.action_slot
assert {fc.data_path for fc in act.fcurves}=={'location','rotation_euler','["grip"]'} and len(act.fcurves)==7
assert not rig.animation_data and not it.animation_data
assert all(not o[key].data.shape_keys.animation_data for key in (m.SOFT,m.WATER))
assert all(len(o[key].data.shape_keys.key_blocks)==2 for key in (m.SOFT,m.WATER))

def refresh():
    update();update();assert not m._error,m._error

def xyz(ob):
    x=ob.evaluated_get(dg);M=np.array(x.matrix_world);return m.mesh_points(x.data)@M[:3,:3].T+M[:3,3]

def tris(ob):
    d=ob.evaluated_get(dg).data;v=np.empty(len(d.loop_triangles)*3,np.int32);d.loop_triangles.foreach_get('vertices',v);return v.reshape(-1,3)

def tips():
    r=rig.evaluated_get(dg);return np.array([tuple(r.matrix_world@r.pose.bones[m.bone(i,2)].tail) for i in range(5)])

def move(f):
    s.frame_set(f);refresh();return tips()

def mesh_tree(p,faces):
    remap,inx=np.unique(faces.ravel(),return_inverse=True)
    return BVHTree.FromPolygons(p[remap].tolist(),inx.reshape(-1,3).tolist(),all_triangles=True)

m.register();move(1)
objs=[w]+[o['TL.Nail.'+label] for label in m.DIGITS];arrays=[];start=0
for ob in objs:arrays.append(tris(ob)+start);start+=len(xyz(ob))
tri=np.vstack(arrays);fruit_tri=tris(it);last_key=None;tree=None
report=dict(intersections=[],frames=0,checks=0,actions=[x.name for x in bpy.data.actions],plugin_sha=hashlib.sha256(src.read_bytes()).hexdigest(),builder_sha=hashlib.sha256((root/'src/fit_build.py').read_bytes()).hexdigest(),closeup={},interactive=[],passed=False)
# Distal samples from the actual vertex groups; check the pads, not the webbing.
samples=[];allp=m.mesh_points(w.data)
for i in range(5):
    g=w.vertex_groups[m.bone(i,2)].index
    idx=np.array([v.index for v in w.data.vertices if any(a.group==g and a.weight>.74 for a in v.groups)],dtype=int)
    p=m._live.parts[i];ab=(allp[idx]-p[0])@p[1];samples.append(idx[ab[:,2]<.5])

def check(label,ob=it,dist=False):
    global tree,last_key,bmax,bmin
    report['checks']+=1
    p=np.vstack([xyz(x) for x in objs]);assert np.isfinite(p).all()
    key=(ob.name,tuple(np.array(ob.matrix_world).ravel()))
    if last_key!=key:
        b=xyz(ob);tree=BVHTree.FromPolygons(b.tolist(),tris(ob).tolist(),all_triangles=True);bmin=b.min(0)-.01;bmax=b.max(0)+.01;last_key=key
    # Triangle AABB rejection, also retains faces crossing plane boundaries.
    faces=tri
    for ax in (1,0,2):
        val=p[:,ax];faces=faces[(val[faces]>=bmin[ax]).any(1)&(val[faces]<=bmax[ax]).any(1)]
        if not len(faces):break
    if len(faces):
        hand=mesh_tree(p,faces);pairs=hand.overlap(tree)
        if pairs:
            loc=p[faces[[a for a,b in pairs]]].reshape(-1,3).mean(0)-np.array(ob.location)
            info=[str(label),ob.name,len(pairs),loc.round(2).tolist()];report['intersections'].append(info);print('OVERLAP',info,flush=True)
    if dist:
        nearest=[];pts=[]
        for idx in samples:
            d,j=min((float(tree.find_nearest(q)[3]),k) for k,q in enumerate(p[idx]));nearest.append(round(d,3));pts.append((p[idx[j]]-np.array(ob.location)).round(2).tolist())
        report['closeup'][str(label)]=dict(pad_mm=nearest,positions=pts)
        print('pads',label,nearest,pts,flush=True)
    return p

motion=[];times=[];closure=[]
for f in range(1,121):
    t=move(f);assert m._live.station==3
    motion.append(t);times.append(m._live.ms);closure.append(m._live.closures)
    p=check(f,dist=f in (1,44,57,66,78,120));report['frames']+=1
    if f in [1,10,19,26,29,36,42,48,50,52,54,56,57,66,78,84,90,103,115,120]:print('frame',f,round(w['grip'],3),np.round(m._live.closures,2),'hits',m._live.hits,'thumb',np.round(t[-1]-np.array(it.location),2),flush=True)
    if f==66:
        report['hold_tips']=(t-np.array(it.location)).round(3).tolist()
        report['hold_hits']=m._live.hits
        report['pad_regions']=[]
        for i,part in enumerate(m._live.parts):
            local=(allp[part[9]]-part[0])@part[1];t=local[:,1];L=part[2]
            edges=[9.,L[0],sum(L[:2]),sum(L)+.1] if i<4 else [51.,74.,97.1]
            for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
                sel=np.flatnonzero((t>=lo)&(t<hi)&(local[:,2]<-1.))
                close=np.array([float(tree.find_nearest(q)[3]) for q in p[part[9][sel]]])
                band=t[sel[close<=.20]];row=[m.DIGITS[i],j,round(float(close.min()),3),int(len(band)),round(float(np.ptp(band)),2) if len(band)>1 else 0.]
                report['pad_regions'].append(row)
        print('patch',report['pad_regions'],flush=True)
        held=motion[-1];report['hold_intertip_min']=round(float(min(np.linalg.norm(a-b) for i,a in enumerate(held) for b in held[i+1:])),3)
        # Check non-adjacent finger regions independently of the fruit.
        digits=[]
        for i,k in enumerate(m.DIGITS):
            gs={w.vertex_groups[m.bone(i,j)].index for j in (0,1,2)}
            mask=np.array([sum(a.weight for a in v.groups if a.group in gs)>.8 for v in w.data.vertices]);ft=arrays[0];ft=ft[mask[ft].all(1)];digits.append(mesh_tree(p,np.vstack([ft,arrays[i+1]])))
        report['hold_finger_pairs']=[[i,j,len(a.overlap(b))] for i,a in enumerate(digits) for j,b in enumerate(digits) if i<j and a.overlap(b)]
        print('cross-finger overlap',report['hold_finger_pairs'],flush=True)
report['solver_ms_p50_p95']=np.percentile(times,[50,95]).round(3).tolist();steps=np.linalg.norm(np.diff(motion,axis=0),axis=2)
report['peak_step_mm']=steps.max(0).round(3).tolist();report['peak_from_frames']=(1+steps.argmax(0)).tolist()
report['repeat_error_mm']=max(float(np.max(np.linalg.norm(move(f)-motion[f-1],axis=1))) for f in [66,1,89,51,120,38,66]);print('peak',report['peak_step_mm'],report['peak_from_frames'],'repeat',report['repeat_error_mm'],flush=True)
orig=it.location.copy();home=w.location.copy();scale=it.scale.copy();theta=it.rotation_euler.copy();base=tips()
for ax,step in [(0,4.),(0,-5.),(1,5.),(1,-4.),(2,10.),(2,-14.)]:
    it.location=orig;it.location[ax]+=step;refresh();d=np.linalg.norm(tips()-base,axis=1);report['interactive'].append([ax,step,d.round(2).tolist()]);check('move-%d-%g'%(ax,step));print('same frame',s.frame_current,ax,step,d.round(2),'gaps',np.round(m._live.finger_gap,2),flush=True)
for ax,delta in [(0,-60.),(0,60.),(0,-39.),(1,-140.),(1,-42.),(1,-72.),(2,55.),(2,105.)]:
    it.location=orig;it.location[ax]+=delta;refresh();check('large-%d-%g'%(ax,delta))
    if ax==1 and delta==-140:assert m._live.lift==0.
it.location=orig
for sc in (.92,1.08,1.16):
    it.scale=(sc,sc,1.);refresh();check('scale'+str(sc))
it.scale=scale
for a in [-.14,.14]:it.rotation_euler.z=a;refresh();check('rotate'+str(a))
it.rotation_euler=theta;refresh();assert s.frame_current==66
w['grip']=.20;w.update_tag();refresh();report['open_change_mm']=np.linalg.norm(tips()-base,axis=1).round(2).tolist();check('open');w['grip']=1.;w.update_tag();refresh();check('reclose')
report['restore_error_mm']=float(np.max(np.linalg.norm(tips()-base,axis=1)))
assert s.frame_current==66 and len(bpy.data.actions)==1 and not rig.animation_data
w.animation_data_clear();w.location=s['TL_arch_input'][:3];w.rotation_euler=s['TL_arch_input'][3:];refresh();assert m._live.station==0
check('arch-screenshot',o[m.HARD],True);report['arch_angles']=[[round(-rig.pose.bones[m.bone(i,j)].rotation_euler.x/m.RAD,1) for j in range(3)] for i in range(5)]
print('arch angles',report['arch_angles'],'restore',report['restore_error_mm'],'reopen',report['open_change_mm'],'timing',report['solver_ms_p50_p95'],flush=True)
assert not w.data.shape_keys.animation_data and len(w.data.shape_keys.key_blocks)==2
report['passed']=bool(len(report['pad_regions'])==14 and all(z[3]>=45 and z[4]>6. for z in report['pad_regions']) and not report['intersections'] and report['hold_hits']==5 and not report['hold_finger_pairs'] and max(report['closeup']['66']['pad_mm'])<1.3 and min(report['closeup']['1']['pad_mm'])>25. and max(report['peak_step_mm'])<18. and min(report['open_change_mm'])>15. and max(report['interactive'][0][2])>1. and max(report['repeat_error_mm'],report['restore_error_mm'])<.01 and all(a[0]>-10. and a[1]>18. for a in report['arch_angles'][:4]))
file='fit_check.json' if Path(bpy.data.filepath).stem=='fit_stage' else 'fit_disk_check.json';(root/'review'/file).write_text(json.dumps(report,indent=2,ensure_ascii=False),'utf8')
m.unregister();print('PASS',report['passed']);assert report['passed'],file
