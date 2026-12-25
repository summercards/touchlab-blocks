from pathlib import Path
import bpy,importlib.util,sys
root=Path(base);s=bpy.context.scene
assert (root/'TouchLab_Live.blend').samefile(bpy.data.filepath) and s.get('tl_live_v2')
key='_touchlab_live_session'
if key not in sys.modules:
    assert not hasattr(bpy.types,'TLL_PT_live')
    spec=importlib.util.spec_from_file_location(key,root/'touchlab_live.py');m=importlib.util.module_from_spec(spec);sys.modules[key]=m
    try:spec.loader.exec_module(m);m.register()
    except Exception:
        del sys.modules[key];raise
else:m=sys.modules[key]
if getattr(bpy.types,'blendermcp_server',None) and hasattr(s,'blendermcp_server_running'):s.blendermcp_server_running=True
m.dispatch(s);bpy.context.view_layer.update()
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':area.spaces.active.show_region_ui=True;area.tag_redraw()
print('enabled',hasattr(bpy.types,'TLL_PT_live'),bpy.app.timers.is_registered(m._time_step),m._error, m._live and m._live.hits, s.frame_current, bpy.context.view_layer.objects.active.name, list(bpy.data.actions))
