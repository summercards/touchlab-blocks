from pathlib import Path
import sys,bpy,hashlib,json,numpy as np
q=Path(__file__).resolve().parent
parent,project,case,name=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,str(Path(parent).resolve()))
sys.path.append(str(q))
from dome_contact import sample
import touchlab_tissue as t
assert Path(t.__file__).parent.parent==Path(parent).resolve()
c=bpy.context
bpy.ops.wm.open_mainfile(filepath=str(Path(project).resolve()),load_ui=False,use_scripts=False)
t.register();f=t.flow
out=dict(version=t.bl_info['version'],profile=int(case),sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(t.__file__).parent.glob('*.py')},project=hashlib.sha256(Path(project).read_bytes()).hexdigest(),trials={})
for s in sorted(list(bpy.data.scenes),key=lambda s:s.get("trio_id")!=5):
 k=s['trio_id'];c.window.scene=s;s.frame_set(1);c.view_layer.update()
 if int(case)>=0:assert bpy.ops.tlt.profile(style=int(case))=={'FINISHED'}
 v=f.reset(s)
 m=v.o['ball'].material_slots[0].material
 shader=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
 assert all(shader.inputs[a].default_value==0 for a in ('Coat Weight','Specular IOR Level','Transmission Weight'))
 right=np.asarray(s.camera.matrix_world)[:2,0]
 right=right/np.linalg.norm(right)
 rows=out['trials'][k]=[]
 for i in range(1,s.frame_end+1):
    s.frame_set(i);c.view_layer.update()
    v=f.tick(s);c.view_layer.update();e=v.soft
    assert v.frame==i and not f._errors and not t.fixed._error
    row=sample(f,v,i)
    mesh=v.o['ball'].evaluated_get(c.evaluated_depsgraph_get()).data
    if i==1:
        ij=np.empty(len(mesh.edges)*2,'i');mesh.edges.foreach_get('vertices',ij);ij=ij.reshape(-1,2)
        xyz=np.empty(3*len(mesh.vertices),'f')
    mesh.vertices.foreach_get('co',xyz);x=xyz.reshape(-1,3).astype(float)
    a,b=ij.T;ok=(x[a,2]>120)!=(x[b,2]>120)
    l=x[a[ok]];h=x[b[ok]]
    d=l+(h-l)*((120-l[:,2])/(h[:,2]-l[:,2]))[:,None]
    proj=d[:,:2]@right
    row.update(side=float((proj.min()+proj.max())*.5),axis=float(e.dome_q[1:]@right),kick=e.dome_kick,
        sag=e.dome_reference,dent=e.dome_peak,milk=v.total/1000,air=v.jet.volume/1000,wet=(v.h.sum()+v.wrap.sum())/1000,
        bounced=v.jet.bounced,impulse=e.hit,style=v.style,flight=sum(d[3]==2 for d in v.jet.items))
    row.update(weights=e.load_share.tolist(),area=e.patch_area.tolist(),reaction=e.tissue_load.tolist(),near_volume=e.local_volume)
    assert np.isfinite(e.dent).all() and 0.<=min(e.tissue_load) and max(e.tissue_load)<=1.
    if any(e.tissue_load):assert abs(sum(e.load_share)-1.)<1.e-6
    rows.append(row)
    if row['overlaps'] or i%24==0:print('Frame',k,i,row['overlaps'],round(row['volume_change_pct'],4),round(row['side'],2),round(row['dent'],2),flush=True)
 print('DONE',k,len(rows),'overlaps',sum(a['overlaps'] for a in rows),flush=True)
 Path(name).write_text(json.dumps(out,default=float,indent=1),'utf8')
t.unregister()
for k,r in out['trials'].items():
 assert max(abs(a['volume_change_pct']) for a in r)<.5
 assert sum(a['overlaps'] for a in r)==0
 if k==1:assert max(a['side'] for a in r)>2 and min(a['side'] for a in r)<-2
 if k==2:assert max(a['dent'] for a in r[35:])>max(a['dent'] for a in r[:30])>1
 if k==3:
    assert min(min(a['gaps'][:1]+a['gaps'][2:]) for a in r)>2.
    assert r[50]['gaps'][1]<1. and r[17]['gaps'][1]<1.
 if k==5:
    assert max(x['gaps'][1] for x in r[21:89])<1.
    assert max(x['reaction'][0] for x in r[101:])==0.
    assert max(x['finger_load'][0] for x in r[36:48])-min(x['finger_load'][0] for x in r[36:48])<.04
 if k==4:assert r[-1]['style']==4 and r[-1]['bounced'] and r[-1]['air']<.1 and max(a['wet'] for a in r)>1.
print('PASS',case)
