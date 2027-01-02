import bpy,sys
from pathlib import Path
root=Path.cwd().parents[2]
release=root/'Releases/TouchLab-Clay-1.18'
sys.path.insert(0,str(release/'touchlab_tissue.zip'))
import touchlab_tissue as addon
bpy.ops.wm.open_mainfile(filepath=str(root/'ClayCycle/ClayCycle.blend'))
scene=bpy.context.scene
assert scene.frame_end==1160
scene['tl_clay_scene']=True
scene['tl_clay_mode']='cycle'
scene['tl_clay_baked']=True
addon.clay_cycle.ensure_props(scene)
for name,role in [('Slime','slime'),('Hand.R','hand'),('Cuff','cuff'),('Track','track'),('Backdrop','backdrop')]:
    scene.objects['Clay | '+name]['tl_clay_role']=role
wrist=bpy.data.objects.new('Clay | Wrist.R',None)
scene.collection.objects.link(wrist)
wrist['tl_clay_role']='wrist'
wrist.empty_display_type='SPHERE'
wrist.empty_display_size=15
wrist.show_in_front=True
wrist.location=scene.objects['Clay | Hand.R'].location
bpy.context.view_layer.objects.active=wrist
wrist.select_set(True)
addon.clay_material.apply(None,scene)
for area in bpy.context.screen.areas:
    if area.type=='VIEW_3D':
        area.spaces.active.shading.color_type='MATERIAL'
bpy.ops.wm.save_as_mainfile(filepath=str(release/'Clay.blend'),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(release/'Clay.blend'))
scene=bpy.context.scene
for frame in (1,370,448,750,1009,1160):
    scene.frame_set(frame)
    for name in ('Slime','Hand.R'):
        keys=scene.objects['Clay | '+name].data.shape_keys
        assert keys.eval_time==keys.key_blocks[frame-1].frame
print('Playback OK')
scene.frame_set(1); addon.register()
bpy.ops.tlt.clay_bake()
assert not scene['tl_clay_baked']
addon.unregister()

