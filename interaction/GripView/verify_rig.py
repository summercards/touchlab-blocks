import bpy,sys,numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as t
t.register()
from touchlab_tissue import gravity_lab as lab,grav_rig,palm,gravity as g
bpy.ops.wm.open_mainfile(filepath=str(root/'Gravity.blend'))
report={}
for s in bpy.data.scenes:
    bpy.context.window.scene=s
    rig=palm.objects(s)['rig']
    assert len(rig.pose.bones)==20
    rig.hide_set(False)
    errors=[]
    for f in (1,12,22,30,33,45,60,101,121,5):
        s.frame_set(f)
        bpy.context.view_layer.update()
        dg=bpy.context.evaluated_depsgraph_get()
        arm=rig.evaluated_get(dg)
        p=lab.state(s)['bones']
        for i,chain in enumerate(grav_rig._CHAINS):
            for j,name in enumerate(chain):
                bone=arm.pose.bones[name]
                errors.extend([float(np.linalg.norm(np.array(bone.head)-p[i,j])),float(np.linalg.norm(np.array(bone.tail)-p[i,j+1]))])
    report[s.name]=max(errors)
    print(s.name,max(errors),flush=True)
assert max(report.values())<.001
(root/'rig-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
t.unregister()

