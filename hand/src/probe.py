import bpy,os,sys,json
s=bpy.context.scene
r=s.objects.get('TL.Hand.R')
print(json.dumps(dict(file=bpy.data.filepath,dirty=bpy.data.is_dirty,mode=bpy.context.mode,playing=bpy.context.screen.is_animation_playing,objects=len(s.objects),first=list(s.objects.keys())[:5],scene=s.name,frame=s.frame_current,range=[s.frame_start,s.frame_end],addon=hasattr(bpy.types,'TL_PT_hand_contact'),plugfile=os.path.isfile(os.path.join(bpy.utils.user_resource('SCRIPTS',path='addons'),'touchlab_contact.py')),arm=len(r.data.bones) if r else 0, mcp=bool(getattr(bpy.types,'blendermcp_server',None)),view=[(a.spaces.active.region_3d.view_perspective,a.spaces.active.shading.type,a.spaces.active.overlay.show_overlays) for a in bpy.context.screen.areas if a.type=='VIEW_3D']),ensure_ascii=False))
if r:
    print('pose',tuple(r.location),'index',tuple(r.pose.bones['Index.01.R'].rotation_euler),'slots',[(a.name,len(a.slots)) for a in bpy.data.actions])
    print('active',bpy.context.view_layer.objects.active.name if bpy.context.view_layer.objects.active else None,'surfaces',[(x.name,len(x.data.shape_keys.key_blocks)) for x in s.objects if x.type=='MESH' and x.data.shape_keys])
