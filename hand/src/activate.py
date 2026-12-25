from pathlib import Path
import bpy,importlib.util,sys
root=Path(base);s=bpy.context.scene
assert (root/'TouchLab.blend').samefile(bpy.data.filepath) and 'TL.Hand.R' in s.objects
assert not bpy.context.screen.is_animation_playing
key='_touchlab_one_session'
if key not in sys.modules:
    assert not hasattr(bpy.types,'TL_PT_hand_contact')
    spec=importlib.util.spec_from_file_location(key,root/'touchlab_contact.py');m=importlib.util.module_from_spec(spec);sys.modules[key]=m
    try:spec.loader.exec_module(m);m.register()
    except Exception:
        del sys.modules[key];raise
else: m=sys.modules[key]
m.validate(s)
if getattr(bpy.types,'blendermcp_server',None) and hasattr(s,'blendermcp_server_running'): s.blendermcp_server_running=True
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        space=area.spaces.active;space.show_region_ui=True;area.tag_redraw()
print('registered',hasattr(bpy.types,'TL_PT_hand_contact'), bpy.ops.touchlab.solve.poll(),s.frame_current)
