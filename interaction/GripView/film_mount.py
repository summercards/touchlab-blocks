"""Actual fixed-camera View3D captures, with and without TouchLab diagnostics.

blender --factory-startup -p 20 30 1536 940 --python-exit-code 1 -P film_mount.py -- sample
Replace sample with all to capture clean and debug passes at 30 samples/s.
"""
import addon_utils
import bpy
import hashlib
import json
import numpy as np
from pathlib import Path
import sys
import tempfile
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
MODE = sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'sample'
OUT=ROOT / ('mount_sample' if MODE=='sample' else 'mount_frames')
bpy.context.preferences.view.show_splash = False
installation = tempfile.TemporaryDirectory()
with zipfile.ZipFile(ROOT / 'touchlab_tissue.zip') as package:
    package.extractall(installation.name)
sys.path.insert(0, installation.name)
addon = addon_utils.enable('touchlab_tissue', default_set=True)
assert addon and addon.bl_info['version'] == (1, 26, 0)
assert installation.name in addon.__file__
bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'Mounted.blend'))


def configure(view, scene, debug):
    options = scene.tl_inspect
    options.enabled = debug
    if debug:
        options.surface = options.heat = options.bones = True
        options.contacts = options.arrows = options.legend = True
        options.skin = False
    view.show_region_header = False
    view.show_region_ui = False
    view.show_region_toolbar = False
    view.overlay.show_overlays = False
    view.show_gizmo = False
    view.shading.type = 'SOLID'
    view.shading.color_type = scene.display.shading.color_type
    view.shading.background_type = 'WORLD'
    view.shading.show_specular_highlight = False
    view.use_local_camera = False
    view.camera = scene.camera
    scene.camera.data.passepartout_alpha = 0.
    view.region_3d.view_perspective = 'CAMERA'
    view.region_3d.view_camera_zoom = 29.289322
    view.region_3d.view_camera_offset = (0., 0.)


def geometry_signature(objects):
    digest = hashlib.sha256()
    for obj in objects:
        v = np.empty((len(obj.data.vertices), 3), dtype='f')
        obj.data.vertices.foreach_get('co', v.ravel())
        if not len(v) or not np.isfinite(v).all():
            raise ValueError(f'Invalid {obj.name} coordinates')
        digest.update(v)
        digest.update(np.asarray(obj.matrix_world, dtype='f'))
    return digest.hexdigest()


def sequence():
    from touchlab_tissue import mount_lab as lab
    win=bpy.context.window
    area=max((a for a in win.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width*a.height)
    view=area.spaces.active
    captures={}
    waiting=None
    def drawn():
        if waiting is None or captures:return
        ctx=bpy.context
        if ctx.area==area and ctx.scene==scene and ctx.space_data.camera==scene.camera and ctx.region_data.view_perspective=='CAMERA' and (scene.frame_current,bool(scene.tl_inspect.enabled))==waiting:
            w,h=ctx.region.width,ctx.region.height
            captures['img']=(w,h,None)
    handler=bpy.types.SpaceView3D.draw_handler_add(drawn,(), 'WINDOW','POST_PIXEL')
    try:
        cases=list(range(22)) if MODE=='all' else [0,1,2,3,4,5,6,7,16,20,21]
        if len(sys.argv)>sys.argv.index('--')+2:cases=list(map(int,sys.argv[sys.argv.index('--')+2:]))
        for idx in cases:
            scene=win.scene=next(s for s in bpy.data.scenes if s['tm_case']==idx)
            assert scene.frame_end==106 and scene.render.fps==30
            meshes=sorted((o for o in scene.objects if o.get('palm620') in ('hand','gel')),key=lambda o:o.name)
            assert len(meshes)==2
            folder=OUT/f'{idx:02d}'
            folder.mkdir(exist_ok=True,parents=True)
            proj=None
            for debug in [False,True]:
                take='debug' if debug else 'clean'
                configure(view,scene,debug)
                view.shading.show_cavity=True
                view.shading.cavity_type='WORLD'
                view.shading.show_shadows=True
                view.shading.shadow_intensity=.33
                scene.frame_set(1)
                area.tag_redraw()
                yield .12
                hashes=[]
                frames=[49] if MODE=='sample' else range(1,107)
                for frame in frames:
                    scene.frame_set(frame)
                    bpy.context.view_layer.update()
                    captures.clear()
                    waiting=(frame,debug)
                    area.tag_redraw()
                    deadline=time.monotonic()+10
                    yield .003
                    while not captures:
                        assert time.monotonic()<deadline
                        area.tag_redraw()
                        yield .003
                    waiting=None
                    w,h,img=captures.pop('img')
                    cam=np.asarray(view.region_3d.perspective_matrix).round(6).tolist()
                    if proj is None:proj=cam
                    assert proj==cam and scene.frame_current==frame
                    hashes.append(geometry_signature(meshes))
                    target=folder/(take+'.png' if MODE=='sample' else f'{take}{frame:03d}.png')
                    with bpy.context.temp_override(window=win,area=area):
                        assert bpy.ops.screen.screenshot_area(filepath=str(target))=={'FINISHED'}
                if debug:assert hashes==clean
                else:clean=hashes
                print('DONE',idx,take,len(hashes),w,h,flush=True)
            (folder/'capture.json').write_text(json.dumps(dict(scene=scene.name,projection=proj,matched=True,mesh_hashes=hashes)))
            lab.clear()
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler,'WINDOW')
    print('PASS',MODE,flush=True)

def tick():
    try:
        return next(iterator)
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
    finally:
        if iterator.gi_frame is None:
            try:
                addon_utils.disable('touchlab_tissue', default_set=True)
            finally:
                bpy.ops.wm.quit_blender()


iterator = sequence()
bpy.app.timers.register(tick, first_interval=.7)
