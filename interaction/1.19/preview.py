import bpy,sys
from pathlib import Path
root=Path.cwd()
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as addon
addon.register()
bpy.ops.tlt.inverted_dome()
scene=bpy.context.scene
scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_percentage=70
shade=scene.display.shading
shade.color_type='MATERIAL'
shade.show_cavity=True
shade.cavity_type='WORLD'
scene.display.matcap_ssao_distance=9
scene.camera.location=(41,-820,290)
scene.camera.data.ortho_scale=178
scene['clay_manual']=True
roles=addon.clay_cycle.objects(scene)
roles['wrist'].location.z+=15
scene['clay_manual_grip']=.92
for amount,label in [(0.,'before'),(1.2,'after')]:
    scene['clay_overlap']=amount
    scene.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath=str(root/(label+'.png'))
    bpy.ops.render.render(write_still=True)
addon.unregister()
