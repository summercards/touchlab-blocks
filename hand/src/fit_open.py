"""Hand off only the checked local file to the exact source session. No permanent install."""
from pathlib import Path
import bpy, sys, hashlib, json, importlib.util
root=Path(base); dest=root/'TouchLab_Fit.blend'; src=root/'touchlab_fit.py'
oldkey='_touchlab_grip_session'; newkey='_touchlab_fit_session'
assert not bpy.app.background and getattr(bpy.types,'blendermcp_server',None)
report=json.loads((root/'review/fit_disk_check.json').read_text('utf8'))
assert report['passed'] and not report['intersections'] and report['frames']==120 and report['checks']==142
assert report['hold_hits']==5 and len(report['pad_regions'])==14 and not report['hold_finger_pairs']
assert report['plugin_sha']==hashlib.sha256(src.read_bytes()).hexdigest()
assert report['builder_sha']==hashlib.sha256((root/'src/fit_build.py').read_bytes()).hexdigest()
assert hashlib.sha256(dest.read_bytes()).hexdigest()=='0d102b0acda9c0c7802b20ee5206d6b441bcfcb16500805e68c39456e537e86d'
if dest.samefile(bpy.data.filepath) and newkey in sys.modules:
    print('Fit is already active; no operation.')
else:
    assert (root/'TouchLab_Grip.blend').samefile(bpy.data.filepath) and newkey not in sys.modules
    old=sys.modules[oldkey]; assert old.bl_info['version']==(2,1,0) and not old._error
    exec(compile((root/'src/fit_snapshot.py').read_text('utf8'),'fit_snapshot.py','exec'),{'base':str(root)})
    spec=importlib.util.spec_from_file_location(newkey,src); new=importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
    assert new.bl_info['version']==(2,2,0) and not bpy.context.screen.is_animation_playing and bpy.context.mode=='OBJECT'
    backup=next(root/'backup'/('Before_Seat_%02d.blend'%i) for i in range(3,100) if not (root/'backup'/('Before_Seat_%02d.blend'%i)).exists())
    assert bpy.ops.wm.save_as_mainfile(filepath=str(backup),copy=True,compress=True,relative_remap=False)=={'FINISHED'}
    assert backup.stat().st_size>5_000_000 and (root/'TouchLab_Grip.blend').samefile(bpy.data.filepath)
    print('Protected',backup.name,backup.stat().st_size)
    old.unregister();sys.modules[newkey]=new
    try:
        new.register()
        assert hasattr(bpy.types,'TLL_PT_live') and bpy.app.timers.is_registered(new._time_step)
        result=bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=True,use_scripts=False)
        assert result=={'FINISHED'} and dest.samefile(bpy.data.filepath)
    except Exception:
        if not bpy.data.filepath or not dest.samefile(bpy.data.filepath):
            try:new.unregister()
            except Exception:
                for cls in reversed(new.classes):
                    if getattr(cls,'is_registered',False):bpy.utils.unregister_class(cls)
            sys.modules.pop(newkey,None);old.register();old.dispatch(bpy.context.scene)
        raise
    else:
        sys.modules.pop(oldkey,None)
        print('Loaded',bpy.data.filepath,result,new.bl_info['version'])
