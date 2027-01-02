import sys
import json
from pathlib import Path
import bpy


root=Path(__file__).resolve().parent
release=root.parents[2]/'Releases'/'TouchLab-Clay-1.20'
sys.path.insert(0,str(root/'touchlab_tissue.zip'))
import touchlab_tissue as addon

addon.register()
bpy.ops.wm.open_mainfile(filepath=str(release/'Grip.blend'))
scene=bpy.context.scene
scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_x=960
scene.render.resolution_y=720
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGB'
scene.render.image_settings.compression=12
scene.display.render_aa='16'
shade=scene.display.shading
shade.color_type='MATERIAL'
shade.show_cavity=True
shade.cavity_type='WORLD'
scene.display.matcap_ssao_distance=6
scene['clay_grip_demo']=True
scene['clay_finger_force']=1.
samples={}
for name,mass,rigid in [('soft',.5,False),('rigid',.5,True),('light',.1,False),('heavy',2.,False)]:
    scene['clay_rigid']=rigid
    scene['clay_mass_kg']=mass
    scene.update_tag()
    samples[name]=[]
    for frame in range(1,181):
        scene.frame_set(frame)
        samples[name].append(addon.clay_cycle._caches[scene.as_pointer()].stats)
        scene.render.filepath=str(root/'frames'/name/f'{frame:03d}.png')
        bpy.ops.render.render(write_still=True)
(root/'readings.json').write_text(json.dumps(samples),encoding='utf8')
addon.unregister()
