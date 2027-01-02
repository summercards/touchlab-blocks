"""Evaluate the loaded surface independently with vertical rays in world mm.
blender -b --factory-startup --disable-autoexec --python-exit-code 9 --python probe.py -- unpacked project.blend output.json
"""
import sys,json,hashlib
from pathlib import Path
import bpy,numpy as np
from mathutils.bvhtree import BVHTree

parent,project,out=map(lambda x:Path(x).resolve(),sys.argv[sys.argv.index('--')+1:])
sys.path.insert(0,str(parent))
sys.dont_write_bytecode=True
import touchlab_tissue as tt
assert Path(tt.__file__).resolve().parent.parent==parent
c=bpy.context
bpy.ops.wm.open_mainfile(filepath=str(project),load_ui=False,use_scripts=False)
tt.register()
f=tt.flow
s=next(s for s in bpy.data.scenes if s.get('trio_id')==3)
c.window.scene=s
s.frame_set(1)
c.view_layer.update()
right=np.asarray(s.camera.matrix_world)[:2,0].copy()
right/=np.linalg.norm(right)
forward=np.array([-right[1],right[0]])
dx=.5
grid=np.arange(-46.,46.01,dx)
X,Y=np.meshgrid(grid,grid)
P=np.stack((X,Y),axis=-1)
origins=[(x,y,240.) for x,y in P.reshape(-1,2)]

def tree(v):
    dg=c.evaluated_depsgraph_get()
    ob=v.o['ball'].evaluated_get(dg)
    m=ob.data
    xyz=np.empty(3*len(m.vertices),'f')
    m.vertices.foreach_get('co',xyz)
    mat=np.asarray(ob.matrix_world)
    verts=xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]
    tri=np.empty(3*len(m.loop_triangles),'i')
    m.loop_triangles.foreach_get('vertices',tri)
    return BVHTree.FromPolygons(verts.tolist(),tri.reshape(-1,3).tolist(),all_triangles=True)

def heights(bvh,rays):
    return np.fromiter((bvh.ray_cast(p,(0.,0.,-1.))[0][2] for p in rays),dtype=float)

def measure(bvh,frame,ref):
    loaded=heights(bvh,origins).reshape(X.shape)
    dh=loaded-static
    centre=P[np.unravel_index(np.argmin(dh),dh.shape)] if ref is None else ref
    assert abs(centre).max()<=20.,centre
    x,y=centre
    d=np.hypot(X-x,Y-y)
    mask=d<=25.
    pos=dh.clip(min=0.)
    neg=(-dh).clip(min=0.)
    theta=np.arctan2(Y-y,X-x)
    plane=(P-centre)@right
    def peak(sector):
        pick=np.unravel_index(np.argmax(np.where(mask&sector,dh,-np.inf)),dh.shape)
        return dict(mm=float(dh[pick]),r_mm=float(d[pick]),xy=P[pick].tolist())
    def trace(axis):
        coords=np.arange(-25.,25.01,.5)
        rays=[(*(centre+w*axis),240.) for w in coords]
        ref=heights(unloaded,rays)
        z=heights(bvh,rays)
        a=(z-ref)
        return dict(s_mm=coords.tolist(),delta_mm=a.tolist(),rest_height_mm=ref.tolist(),height_mm=z.tolist(),
                    left_peak_mm=a[coords<0.].max(),right_peak_mm=a[coords>0.].max())
    sectors=[]
    for angle in range(0,360,30):
        ang=np.mod(np.degrees(theta)-angle+15.,360.)
        sectors.append(peak(ang<30.))
    row=dict(frame=frame,centre_xy=centre.tolist(),depth_mm=neg[mask].max(),highest_mm=pos[mask].max(),
             left_half=peak(plane<0.),right_half=peak(plane>0.),
             above_ml=pos[mask].sum()*dx**2*.001,below_ml=neg[mask].sum()*dx**2*.001,
             positive_area_mm2=float((mask&(dh>.5)).sum()*dx**2),
             profile_right=trace(right),profile_depth=trace(forward),
             profile_x=trace(np.array([1.,0.])),profile_y=trace(np.array([0.,1.])),
             angular_peak_world_30deg=sectors)
    print('MESH',frame,centre,*(round(row[k],4) for k in ('depth_mm','highest_mm','above_ml','below_ml','positive_area_mm2')),
          'LR',round(row['profile_right']['left_peak_mm'],3),round(row['profile_right']['right_peak_mm'],3),flush=True)
    return row

try:
    demo=s['flow_demo']
    s['flow_demo']=False
    v=f.reset(s)
    c.view_layer.update()
    assert v.soft.pad.max()==0 and v.total==0 and v.soft.dome_enabled
    assert abs(v.soft.dome_sag-v.soft.dome_reference)<1.e-6
    unloaded=tree(v)
    static=heights(unloaded,origins).reshape(X.shape)
    report=dict(tissue=tt.bl_info['version'],blender=bpy.app.version,project_sha256=hashlib.sha256(project.read_bytes()).hexdigest(),
                sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(tt.__file__).parent.glob('*.py')},
                preset={k:s.get(k) for k in tt.dome.PRESET_KEYS},
                x_axis=right.tolist(),second_axis=forward.tolist(),step_mm=dx,radius_mm=25.,
                method='Vertical rays through evaluated triangles in a 25 mm disk. Positive is above the unloaded gravity-equilibrated surface. Deep press centre is reused during release.',
                frames={})
    s['flow_demo']=demo
    v=f.reset(s)
    point=None
    for i in range(1,73):
        s.frame_set(i)
        c.view_layer.update()
        v=f.tick(s)
        c.view_layer.update()
        assert v.frame==i and not f._errors and not tt.fixed._error
        if i not in (18,46,51,55,58,62,66,72):continue
        row=measure(tree(v),i,point)
        if i==51:point=np.array(row['centre_xy'])
        report['frames'][str(i)]=row
        out.write_text(json.dumps(report,indent=1,default=float,allow_nan=False),'utf8')
finally:
    tt.unregister()
print('PASS')

