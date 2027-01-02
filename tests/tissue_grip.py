"""Run in Blender 4.5, using factory startup, on the shipped archive and scene.
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tissue_grip.py -- PATH_TO_1_10
"""
from pathlib import Path
import bpy,sys,json,tempfile,zipfile,numpy as np
from mathutils.bvhtree import BVHTree
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dome_contact import verts,triangles

def measure(v):
    dg=bpy.context.evaluated_depsgraph_get()
    b=v.o['ball'].evaluated_get(dg)
    h=v.o['hand'].evaluated_get(dg)
    M=np.asarray(b.matrix_world.inverted()@h.matrix_world)
    p=verts(h.data)@M[:3,:3].T+M[:3,3]
    tree=BVHTree.FromPolygons(verts(b.data).tolist(),triangles(b.data).tolist(),all_triangles=True)
    hand=BVHTree.FromPolygons(p.tolist(),triangles(h.data).tolist(),all_triangles=True)
    assert not hand.overlap(tree),('intersection',v.frame)
    gaps=[]
    for i,part in enumerate(v.parts):
        tips=p[part[9][v.phalanx[i]==2]]
        distances=np.array([tree.find_nearest(x)[3] for x in tips])
        assert (distances<1.).sum()>=20,(v.frame,i)
        gaps.append(float(distances.min()))
    return gaps

def run(tt):
    f=tt.flow;c=bpy.context;s=c.scene
    assert s['trio_id']==1
    w=f.roles(s)['wrist']
    assert abs(w['grip']-.92)<1.e-5 and float(w['force'])==1.
    def step(i):
        s.frame_set(i);c.view_layer.update()
        v=f.tick(s)
        assert not f._errors and not tt.fixed._error and v.frame==i
        return v
    for profile in [2,1,0]:
        s.frame_set(1);c.view_layer.update()
        assert bpy.ops.tlt.profile(style=profile)=={'FINISHED'}
        gaps=[];lifts=[];angles=[]
        for i in range(1,97):
            v=step(i)
            if 21<=i<=70:
                gaps.append(measure(v))
                lifts.append(v.o['rig'].pose.bones['Palm.R'].location.length)
                angles.append([a for a,yaw in v.skin_pose])
                assert v.grip_effort>.95
            if i>=80:assert v.grip_effort<1.e-6
        swing=np.max(np.abs(np.rad2deg(np.diff(angles,axis=0))))
        assert np.max(gaps)<.21 and swing<3.
        assert max(lifts)<(2. if profile==1 else .05)
        print('PASS grip',profile,np.max(gaps,axis=0),max(lifts),swing,flush=True)
    values=[]
    for force in (0.,.25,.5,.75,1.):
        s.frame_set(1);c.view_layer.update()
        w['force']=force;w.update_tag();c.view_layer.update()
        bpy.ops.tlt.profile(style=2)
        delta=[];dent=[]
        for i in range(1,71):
            v=step(i)
            if i>=21:
                delta.append(v.o['rig'].pose.bones['Palm.R'].location.length)
                dent.append(v.soft.dome_peak)
                assert 0.<=v.grip_effort<=force+.0001
        values.append([max(delta),max(dent)])
    print('FORCE',values,flush=True)
    assert np.all(np.diff(values,axis=0)*np.array([-1.,1.])>0)
    assert values[-1][0]<.05
    print('PASS five loads',flush=True)

if __name__=='__main__':
    d=Path(sys.argv[sys.argv.index('--')+1]).resolve()
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(d/'touchlab_tissue.zip') as z:
            assert z.testzip() is None
            z.extractall(td)
        sys.path.insert(0,td)
        import touchlab_tissue as tt
        assert Path(tt.__file__).parent.parent==Path(td)
        bpy.ops.wm.open_mainfile(filepath=str(d/'Tissue-Lab-110-AO.blend'),use_scripts=False,load_ui=False)
        tt.register()
        try:run(tt)
        finally:tt.unregister()
