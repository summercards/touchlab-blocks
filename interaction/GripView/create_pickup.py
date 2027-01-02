import bpy,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import touchlab_tissue as t
t.register()
from touchlab_tissue import pickup_lab as lab,palm
empty=bpy.context.scene
assert bpy.ops.tlt.table_pickup()=={'FINISHED'}
s=bpy.context.scene
bpy.data.scenes.remove(empty)
bpy.context.preferences.filepaths.save_version=0
for f in (1,70,181):
    s.frame_set(f)
    i=lab.state(s)['info']
    print(f,i['status'],i['height'],i['palm'],flush=True)
s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Pickup.blend'),compress=True)
t.unregister()

