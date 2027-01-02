from pathlib import Path
import sys,bpy
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import touchlab_tissue as t
t.register()
from touchlab_tissue import wave_lab as lab
empty=bpy.context.scene
assert bpy.ops.tlt.wave_ball()=={'FINISHED'}
s=bpy.context.scene
bpy.data.scenes.remove(empty)
bpy.context.preferences.filepaths.save_version=0
for f in (1,70,120,140,148,149,153,181,241):
    s.frame_set(f)
    d=lab.state(s)
    i=d['info']
    print(f,i['status'],i['height'],i['palm'],i['size_z'],i['size_x'],d['volume_error'],flush=True)
s.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Wave.blend'),compress=True)
t.unregister()

