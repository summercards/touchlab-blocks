from pathlib import Path
import bpy,sys,numpy as np
root=Path(base);s=bpy.context.scene;ctx=bpy.context;m=sys.modules['_touchlab_grip_session']
assert (root/'TouchLab_Grip.blend').samefile(bpy.data.filepath) and s.get(m.MARK)
assert (root/'backup/Before_Grip_01.blend').is_file()
w=s.objects[m.SKIN];it=s.objects[m.FRUIT];r=s.objects[m.RIG];area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
print('desktop',s.name,len(s.objects),'frame',s.frame_current,'dirty',bpy.data.is_dirty,'playing',ctx.screen.is_animation_playing,'MCP',bool(getattr(bpy.types,'blendermcp_server',None)),'timer',bpy.app.timers.is_registered(m._time_step),'panel',hasattr(bpy.types,'TLL_PT_live'),'handlers',[getattr(bpy.app.handlers,h).count(fn) for h,fn in m.hooks])
assert ctx.mode=='OBJECT' and not ctx.screen.is_animation_playing and s.frame_current==66 and abs(w['grip']-1.)<1.e-6 and tuple(it.location)==(920.,0.,0.) and len(bpy.data.actions)==1 and not r.animation_data and not bpy.data.is_dirty,'User may be editing; do not move anything.'
if getattr(bpy.types,'blendermcp_server',None) and hasattr(s,'blendermcp_server_running'):s.blendermcp_server_running=True
area.spaces.active.show_region_ui=True;reg=next(reg for reg in area.regions if reg.type=='UI')
with ctx.temp_override(area=area,region=reg):
    if reg.active_panel_category!='TouchLab':reg.active_panel_category='TouchLab'
    area.tag_redraw()
m.dispatch(s);update=ctx.view_layer.update;dg=ctx.evaluated_depsgraph_get()
def actual(label):
    update();update();v=m._live;assert not m._error and s.frame_current==66 and not r.animation_data and len(bpy.data.actions)==1
    rr=r.evaluated_get(dg);pts=np.array([tuple(rr.matrix_world@rr.pose.bones[m.bone(i,2)].tail) for i in range(5)])
    print(label,'frame',s.frame_current,'strength',w['grip'],'hits',v.hits,'tick',v.ticks,'ms',round(v.ms,2),'tips x',pts[:,0].round(2))
    return pts
ref=actual('grasp');loc=it.location.copy();strength=w['grip']
try:
    it.location.x+=4.;moved=actual('fruit +4 mm');it.location=loc;w['grip']=.2;w.update_tag();opened=actual('open')
finally:
    it.location=loc;w['grip']=strength;w.update_tag();restored=actual('restored');area.tag_redraw()
print('moved',np.linalg.norm(moved-ref,axis=1).round(2),'opened',np.linalg.norm(opened-ref,axis=1).round(2),'restore',np.max(np.abs(restored-ref)),'category',reg.active_panel_category,'dirty',bpy.data.is_dirty)
assert np.linalg.norm(moved-ref,axis=1).max()>5 and np.linalg.norm(opened-ref,axis=1).min()>15 and np.max(np.abs(restored-ref))<.001 and m._live.hits==5
