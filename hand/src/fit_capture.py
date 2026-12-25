"""Capture the restored viewport without changing the view, frame, input or selection."""
import bpy,sys,time
from pathlib import Path
import numpy as np
root=Path(base);ctx=bpy.context;s=ctx.scene
assert (root/'TouchLab_Fit.blend').samefile(bpy.data.filepath) and s.get('tl_fit_v22')
m=sys.modules['_touchlab_fit_session'];v=m._live
area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
a=area.spaces.active.region_3d;reg=next(r for r in area.regions if r.type=='UI')
print('Fit',s.frame_current_final,'playing',ctx.screen.is_animation_playing,'dirty',bpy.data.is_dirty,'grip',s.objects['TL.Skin']['grip'],'pads',v.bands,'fingers',v.hits,'error',m._error,'tab',reg.active_panel_category,'view',tuple(a.view_rotation),tuple(a.view_location),a.view_distance,area.width,area.height)
if s.frame_current_final==66 and not ctx.screen.is_animation_playing and not bpy.data.is_dirty and v.bands==14 and not m._error:
    same=a.view_perspective=='ORTHO' and np.allclose(a.view_location,(872.,0.,124.)) and abs(a.view_distance-567.360046)<.01 and np.allclose(a.view_rotation,(-.955778539,-.293228388,.006588519,.021474648),atol=1.e-6)
    target=root/'review'/('fit-viewport.png' if same else 'fit-viewport-alternate.png')
    if not target.exists():
        with ctx.temp_override(area=area):
            print(bpy.ops.screen.screenshot_area(filepath=str(target)),target.name,'matches rear source',same)
