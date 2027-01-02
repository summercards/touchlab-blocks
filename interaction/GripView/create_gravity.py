import bpy,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import touchlab_tissue as t
t.register()
from touchlab_tissue import gravity_lab as lab,palm,flow
empty=bpy.context.scene
for i in range(6):
    assert bpy.ops.tlt.gravity_lab(test=str(i))=={'FINISHED'}
    s=bpy.context.scene
    s.frame_set(25)
    print(s.name,lab.state(s)['info']['status'],flush=True)
    s.frame_set(1)
bpy.data.scenes.remove(empty)
bpy.context.window.scene=bpy.data.scenes[2]
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Gravity.blend'),compress=True)
t.unregister()

