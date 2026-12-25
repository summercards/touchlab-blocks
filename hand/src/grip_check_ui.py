import bpy,sys,time
from pathlib import Path
root=Path(base);assert (root/'TouchLab_Grip.blend').samefile(bpy.data.filepath)
s=bpy.context.scene;w=s.objects['TL.Skin'];it=s.objects['TL.04 | Banana'];r=s.objects['TL.Hand.R'];m=sys.modules['_touchlab_grip_session'];v=m._live
area=max((a for a in bpy.context.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width);reg=next(r for r in area.regions if r.type=='UI')
print('confirmed',bpy.data.filepath,s.frame_current,tuple(it.dimensions),'mesh faces',len(it.data.polygons),'contact',v.hits,'enabled',s['TL_enabled'],'error',m._error,'timer',bpy.app.timers.is_registered(m._time_step),'active',bpy.context.view_layer.objects.active.name,'tab',reg.active_panel_category,'actions',[(a.name,len(a.fcurves)) for a in bpy.data.actions],'rig keys',bool(r.animation_data),'dirty',bpy.data.is_dirty)
if s.frame_current==66 and not bpy.context.screen.is_animation_playing and v.hits==5 and not bpy.data.is_dirty:
    with bpy.context.temp_override(area=area):
        path=root/'review'/('grip-desktop-%d.png'%time.time_ns());print(bpy.ops.screen.screenshot_area(filepath=str(path)),path.name)
