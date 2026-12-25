import bpy,sys,time,os
from pathlib import Path
root=Path(base);assert (root/'TouchLab_Live.blend').samefile(bpy.data.filepath)
s=bpy.context.scene;m=sys.modules['_touchlab_live_session'];w=s.objects[m.SKIN];x=m._live
area=next(a for a in bpy.context.screen.areas if a.type=='VIEW_3D');reg=next(r for r in area.regions if r.type=='UI')
with bpy.context.temp_override(area=area,region=reg):
    if reg.active_panel_category!='TouchLab':reg.active_panel_category='TouchLab';area.tag_redraw()
print('frame',s.frame_current,'actions',len(bpy.data.actions),'hand',tuple(w.location),'station',x.station,'hits',x.hits,'steps',x.ticks,'error',m._error,'pad',x.dent,'drag',x.drag,'timer',bpy.app.timers.is_registered(m._time_step),'mode',bpy.context.mode,'dirty',bpy.data.is_dirty,'category',reg.active_panel_category)
with bpy.context.temp_override(area=area):
    path=root/'review'/('live-screen-%d.png'%time.time_ns());print(bpy.ops.screen.screenshot_area(filepath=str(path)),path.name)
