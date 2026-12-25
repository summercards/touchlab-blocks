"""Temporary UI process for solid viewport inspection. Never run by MCP."""
import bpy,sys,os,importlib.util,traceback
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1];key='touchlab_grip';s=bpy.context.scene
assert (root/'review/grip_stage.blend').samefile(bpy.data.filepath) and '--inspect-grip-ui' in sys.argv and not bpy.app.background
assert not hasattr(bpy.types,'blendermcp_server')
spec=importlib.util.spec_from_file_location(key,root/'touchlab_grip.py');m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m);m.register()
area=max((a for a in bpy.context.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width);sp=area.spaces.active;v=sp.region_3d;it=s.objects[m.FRUIT];w=s.objects[m.SKIN]
steps=iter([('hold',66,None,0),('far',1,None,0),('side',66,(-1.,-.1,-.2),254),('rear',66,(.23,1.,-.2),340),('between',44,None,0),('arch',0,None,0)])
current=None

def run():
    global current
    try:
        if current is not None:
            with bpy.context.temp_override(area=area):
                out=root/'review'/('grip-ui-'+current+'.png');print('viewport',current,bpy.ops.screen.screenshot_area(filepath=str(out)),flush=True)
        row=next(steps,None)
        if row is not None:
            current,f,rot,dist=row
            if f:
                s.frame_set(f);m.fruit_view(sp,it)
                if rot:v.view_rotation=Vector(rot).to_track_quat('-Z','Y');v.view_distance=dist
            else:
                w.animation_data_clear();w.location=s['TL_arch_input'][:3];w.rotation_euler=s['TL_arch_input'][3:];v.view_rotation=(.56468403,.47179094,-.43416908,-.51965594);v.view_location=(-425.27,-80.39,96.);v.view_distance=365.
            bpy.context.view_layer.update();bpy.context.view_layer.update();area.tag_redraw();return .62
    except Exception:print(traceback.format_exc(),flush=True)
    m.unregister();bpy.ops.wm.quit_blender();return None
bpy.app.timers.register(run,first_interval=1.)
