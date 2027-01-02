from pathlib import Path
import sys,bpy
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
bpy.ops.wm.read_factory_settings(use_empty=True)
import touchlab_tissue as t
t.register()
empty=bpy.context.scene
bpy.context.preferences.filepaths.save_version=0
for i in range(22):
    assert bpy.ops.tlt.mount(case=str(i))=={'FINISHED'}
    s=bpy.context.scene
    s.tl_inspect.enabled=False
    if not i:first=s
    print('READY',s.name,flush=True)
bpy.context.window.scene=first
bpy.data.scenes.remove(empty)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Mounted.blend'),compress=True)
t.unregister()

