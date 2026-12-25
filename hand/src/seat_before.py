import bpy,sys,json,time
from pathlib import Path
root=Path(base);s=bpy.context.scene;ctx=bpy.context;v=ctx.view_layer
print(bpy.data.filepath,'dirty',bpy.data.is_dirty,'playing',ctx.screen.is_animation_playing,'mode',ctx.mode,'frame',s.frame_current_final,'acts',[(a.name,len(a.fcurves)) for a in bpy.data.actions])
assert (root/'TouchLab_Grip.blend').samefile(bpy.data.filepath) and s.get('tl_grip_v21') and not ctx.screen.is_animation_playing and ctx.mode=='OBJECT'
m=sys.modules['_touchlab_grip_session'];live=m._live;rig=s.objects[m.RIG];w=s.objects[m.SKIN];it=s.objects[m.FRUIT]
area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width);view=area.spaces.active.region_3d
print('current',w.name,tuple(w.location),tuple(w.rotation_euler),tuple(it.location),tuple(it.rotation_euler),tuple(it.scale),s.get('TL_enabled'),dict(w.items()),'gap',rig['gap'],'keys',w.data.shape_keys,'mods',[(mo.name,mo.type) for mo in w.modifiers]);print('solver',m._error,live.station,live.closures,live.finger_gap,live.lift)
print('view',tuple(view.view_location),tuple(view.view_rotation),view.view_distance,'selected',v.objects.active.name)
backup=next(root/'backup'/('Before_Seat_%02d.blend'%i) for i in range(1,100) if not (root/'backup'/('Before_Seat_%02d.blend'%i)).exists());assert bpy.ops.wm.save_as_mainfile(filepath=str(backup),copy=True,compress=True,relative_remap=False)=={'FINISHED'};print('protected',backup.name,backup.stat().st_size)
with ctx.temp_override(area=area):
    out=root/'review'/(backup.stem+'.png');assert not out.exists();print('screenshot',bpy.ops.screen.screenshot_area(filepath=str(out)))
