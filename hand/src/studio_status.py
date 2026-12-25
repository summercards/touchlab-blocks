import bpy,sys
s=bpy.context.scene
print(bpy.data.filepath,bpy.data.is_dirty,s.frame_current)
for ob in s.objects:
 if ob.name in ('TL.Skin','TL.Hand.R','TL.01 | Arch'):
  print(ob.name,tuple(ob.location),tuple(ob.rotation_euler),tuple(ob.scale),[(k,v) for k,v in ob.items() if isinstance(v,(float,int))])
  if ob.type=='ARMATURE':print('palm',tuple(ob.pose.bones['Palm.R'].location))
print([len(getattr(bpy.app.handlers,key)) for key in ('depsgraph_update_post','frame_change_post','load_post','undo_post','redo_post')]);print([(n,bpy.app.timers.is_registered(m._time_step)) for n,m in list(sys.modules.items()) if 'touchlab' in n and hasattr(m,'_time_step')])
