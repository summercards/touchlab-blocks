"""Inspect the same Blender viewpoint and a detail from both sides in a temporary process."""
import bpy,sys,importlib.util,traceback
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1];s=bpy.context.scene;key='touchlab_fit'
assert '--fit-ui' in sys.argv and not bpy.app.background and not hasattr(bpy.types,'blendermcp_server')
assert (root/'review/fit_stage.blend').samefile(bpy.data.filepath)
spec=importlib.util.spec_from_file_location(key,root/'touchlab_fit.py');m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m);m.register();m.dispatch(s)
a=max((a for a in bpy.context.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width);sp=a.spaces.active;v=sp.region_3d
q=v.view_rotation.copy();loc=v.view_location.copy();dist=v.view_distance
from mathutils import Quaternion
front=Quaternion((-.085146256,-.057986498,.559893727,.822135508))
steps=iter([('back',q,loc,dist),('back-detail',q,(918.,0.,128.),191.),('front',front,loc,328.333313)]);current=None

def run():
    global current
    try:
        if current:
            with bpy.context.temp_override(area=a):
                out=root/'review'/('fit-final-'+current+'.png');assert not out.exists();print(current,bpy.ops.screen.screenshot_area(filepath=str(out)),flush=True)
        row=next(steps,None)
        if row:
            current,quat,center,d=row;v.view_rotation=quat;v.view_location=center;v.view_distance=d
            sp.show_region_ui=current!='back-detail'
            bpy.context.view_layer.update();a.tag_redraw();return .50
    except Exception:print(traceback.format_exc(),flush=True)
    m.unregister();bpy.ops.wm.quit_blender();return None
bpy.app.timers.register(run,first_interval=.75)
