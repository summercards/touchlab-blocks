import bpy,sys,os,math
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1]; args=sys.argv[sys.argv.index('--')+1:]
scene=bpy.context.scene;cam=scene.camera
out=root/'review'/args[0];out.mkdir(parents=True,exist_ok=True)
samples=int(args[1]);scene.render.resolution_x=int(args[2]);scene.render.resolution_y=round(int(args[2])*2/3)
if samples>0:
    scene.render.engine='CYCLES';scene.cycles.samples=samples;scene.cycles.use_denoising=True
    scene.cycles.max_bounces=4;scene.cycles.use_adaptive_sampling=False
    cp=bpy.context.preferences.addons['cycles'].preferences
    try:
        cp.compute_device_type='OPTIX';cp.get_devices()
        for d in cp.devices:d.use=(d.type=='OPTIX')
        scene.cycles.device='GPU';scene.cycles.denoiser='OPTIX';scene.cycles.preview_denoiser='OPTIX'
    except Exception as e:print('CPU fallback',e)
    scene.render.use_persistent_data=True
else:scene.render.engine='BLENDER_WORKBENCH'
scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.compression=12
for tok in args[3:]:
    if ':' in tok:
        l,h,st=map(int,tok.split(':'));frames=range(l,h+1,st);view=''
    else:
        view=tok.split('_')[-1] if '_' in tok else '';frames=[int(tok.split('_')[0])]
    for f in frames:
        dest=out/('%03d%s.png'%(f,view));scene.frame_set(f);bpy.context.view_layer.update()
        if view:
            c=cam.copy();c.data=cam.data.copy();scene.collection.objects.link(c);c.animation_data_clear();c.data.animation_data_clear();scene.camera=c
            x=[-445,0,445][(f-1)//104];target=Vector((x,-45,48));offset=Vector((-120,60,780));scale=325
            if view=='side':target=Vector((x,-13,46));offset=Vector((-650,70,61));scale=211
            if view=='near':target=Vector((x,-3,46));offset=Vector((-198,510,110));scale=185
            if view=='hand':target=Vector((x,-76,75));offset=Vector((-70,80,730));scale=340
            c.location=target+offset;c.rotation_euler=(-offset).to_track_quat('-Z','Y').to_euler();c.data.ortho_scale=scale
        scene.render.filepath=str(dest);bpy.ops.render.render(write_still=True)
        if view:scene.camera=cam;bpy.data.objects.remove(c,do_unlink=True)
