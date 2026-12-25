from pathlib import Path
import bpy,sys
root=Path(base);s=bpy.context.scene
assert (root/'TouchLab.blend').samefile(bpy.data.filepath) and (root/'TouchLab_Live.blend').is_file()
assert bpy.context.mode=='OBJECT' and not bpy.context.screen.is_animation_playing
assert len(s.objects)==40 and s.frame_current==52 and len(bpy.data.actions)==5 and bpy.context.view_layer.objects.active==s.objects['TL.Skin']
assert all(abs(x)<1e-6 for x in s.objects['TL.Skin'].location) and abs(s.objects['TL.Hand.R'].location.x+441.102)<.002
assert (root/'backup/Before_Live_01.blend').is_file()
final_backup=root/'backup/Before_Live_02.blend'
assert not final_backup.exists()
assert bpy.ops.wm.save_as_mainfile(filepath=str(final_backup),copy=True,compress=True)=={'FINISHED'} and final_backup.stat().st_size>1_000_000
if '_touchlab_one_session' in sys.modules and hasattr(bpy.types,'TL_PT_hand_contact'):
    sys.modules['_touchlab_one_session'].unregister();sys.modules.pop('_touchlab_one_session')
print('protected original',final_backup.name,'loading new file',bpy.ops.wm.open_mainfile(filepath=str(root/'TouchLab_Live.blend'),load_ui=True,use_scripts=False))
