from pathlib import Path
import bpy
root=Path(base);filepath=root/'TouchLab.blend'
assert filepath.is_file() and (root/'backup/Before_TouchLab.blend').is_file()
assert not bpy.data.filepath and not bpy.data.is_dirty and bpy.context.mode=='OBJECT' and not bpy.context.screen.is_animation_playing and len(bpy.data.scenes)==1 and set(bpy.data.objects.keys())=={'Camera','Cube','Light'},'The current scene has changed; preserving it.'
print('open',bpy.ops.wm.open_mainfile(filepath=str(filepath),load_ui=True,use_scripts=False))
