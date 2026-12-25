from pathlib import Path
import bpy,sys,hashlib,json,importlib.util
root=Path(base);dest=root/'TouchLab_Grip.blend';test=json.loads((root/'review/grip_disk_check.json').read_text('utf8'))
assert test['passed'] and not test['intersections'] and test['frames']==120 and dest.stat().st_size>4_000_000
assert test['plugin_sha']==hashlib.sha256((root/'touchlab_grip.py').read_bytes()).hexdigest()
assert (root/'TouchLab_Live.blend').samefile(bpy.data.filepath)
exec(compile((root/'src/grip_snapshot.py').read_text('utf8'),'grip_snapshot.py','exec'),{'base':str(root)})
oldkey='_touchlab_live_session';newkey='_touchlab_grip_session';old=sys.modules[oldkey];assert newkey not in sys.modules
spec=importlib.util.spec_from_file_location(newkey,root/'touchlab_grip.py');new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new)
s=bpy.context.scene;assert s.frame_current==1 and not bpy.context.screen.is_animation_playing and bpy.context.mode=='OBJECT' and bpy.context.view_layer.objects.active==s.objects['TL.Skin']
backup=next(root/'backup'/('Before_Grip_%02d.blend'%i) for i in range(1,100) if not (root/'backup'/('Before_Grip_%02d.blend'%i)).exists())
assert bpy.ops.wm.save_as_mainfile(filepath=str(backup),copy=True,compress=True,relative_remap=False)=={'FINISHED'} and backup.stat().st_size>4_000_000
assert (root/'TouchLab_Live.blend').samefile(bpy.data.filepath)
print('protected',backup.name,backup.stat().st_size)
old.unregister();sys.modules[newkey]=new
try:
    new.register();assert hasattr(bpy.types,'TLL_PT_live') and bpy.app.timers.is_registered(new._time_step)
    result=bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=True,use_scripts=False)
    assert result=={'FINISHED'} and dest.samefile(bpy.data.filepath)
except Exception:
    if not dest.samefile(bpy.data.filepath):
        try:new.unregister()
        except Exception:pass
        sys.modules.pop(newkey,None);old.register();old.dispatch(bpy.context.scene)
    raise
else:
    sys.modules.pop(oldkey,None);print('opened',bpy.data.filepath,result,'v',new.bl_info['version'])
