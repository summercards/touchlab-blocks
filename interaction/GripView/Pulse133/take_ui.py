"""Full Blender window capture with frames checked against the diagnostics."""
import addon_utils
import bpy
import hashlib
import json
import numpy as np
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
PROFILE=os.environ.get('TL_PROFILE','')
if PROFILE=='127': ROOT=ROOT.parent
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
MODE=args[0] if args else 'sample'
if MODE not in ('all','cases','sample'):
    raise ValueError('Use -- all, -- cases or -- sample')
CASES=[int(x)-int(MODE=='cases') for x in args[1:]]
if not CASES:
    CASES=[0,1,2,3,4,5,6,7,16,20,21] if MODE=='sample' else list(range(22))
if len(set(CASES))!=len(CASES) or not all(0<=idx<22 for idx in CASES):
    raise ValueError('Use distinct indices 0–21 for all/sample or scene numbers 1–22 for cases')
CACHE=Path(os.environ.get('TL_MOUNT_CACHE') or (Path(os.environ.get('TEMP') or tempfile.gettempdir()) / 'touchlab-ui-133')).resolve()
if PROFILE:CACHE=CACHE/('profile'+PROFILE)
OUT=CACHE / ('mount_sample' if MODE=='sample' else 'mount_frames')
print('CACHE',OUT,flush=True)
BUILD=hashlib.sha256((ROOT/'Mounted.blend').read_bytes()).hexdigest()
bpy.context.preferences.view.show_splash = False
installation = tempfile.TemporaryDirectory()
with zipfile.ZipFile(ROOT / 'touchlab_tissue.zip') as package:
    package.extractall(installation.name)
sys.path.insert(0, installation.name)
addon = addon_utils.enable('touchlab_tissue', default_set=True)
assert addon and addon.bl_info['version'] == (1, 27 if PROFILE=='127' else 33, 0)
assert installation.name in addon.__file__
bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'Mounted.blend'))


def configure(view, scene, debug):
    options = scene.tl_inspect
    options.enabled = debug
    if debug:
        options.surface = options.heat = options.bones = True
        options.contacts = options.arrows = options.legend = True
        options.skin = False
    view.show_region_header = True
    view.show_region_ui = True
    view.show_region_toolbar = True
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
    view.region_3d.view_camera_zoom = 13. if scene["tm_case"]<20 else 16.
    view.region_3d.view_camera_offset = (.026, 0.)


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
        for idx in CASES:
            scene=win.scene=next(s for s in bpy.data.scenes if s['tm_case']==idx)
            assert scene.frame_end==180 and scene.render.fps==30
            if PROFILE:
                from mathutils import Vector
                assert idx==1
                scene.camera.location=(0,900,0) if PROFILE=="front" else (900,35,0)
                scene.camera.rotation_euler=Vector((0.,-1.,0.) if PROFILE=='front' else (-1.,0.,0.)).to_track_quat('-Z','Y').to_euler()
                scene.camera.data.ortho_scale=441.
            meshes=sorted((o for o in scene.objects if o.get('palm620') in ('hand','gel')),key=lambda o:o.name)
            assert len(meshes)==2
            folder=OUT/f'{idx:02d}'
            folder.mkdir(exist_ok=True,parents=True)
            receipt=folder/'capture.json'
            receipt.write_text('{"matched": false}')
            proj=None
            for debug in [False]:
                take='debug' if debug else 'clean'
                configure(view,scene,debug)
                view.shading.show_cavity=True
                view.shading.cavity_type='WORLD'
                view.shading.show_shadows=True
                view.shading.shadow_intensity=.33
                scene.frame_set(1)
                area.tag_redraw()
                yield .35
                ui=next(a for a in area.regions if a.type=='UI')
                try:ui.active_panel_category='Tissue'
                except Exception as e: print(e,flush=True)
                print(win.width,win.height,area.width,area.height,ui.width,flush=True)
                for a in win.screen.areas:a.tag_redraw()
                yield .38
                hashes=[]
                frames=[49] if MODE=='sample' else range(1,181)
                for frame in frames:
                    scene.frame_set(frame)
                    bpy.context.view_layer.update()
                    captures.clear()
                    waiting=(frame,debug)
                    for a in win.screen.areas:a.tag_redraw()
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
                        status=bpy.ops.screen.screenshot(filepath=str(target))
                    if status!={'FINISHED'} or not target.is_file():
                        raise RuntimeError(f'Capture failed for {target}')
                if debug:assert hashes==clean
                else:
                    clean=hashes
                print('DONE',idx,take,len(hashes),w,h,flush=True)
            receipt.write_text(json.dumps(dict(scene=scene.name,projection=proj,matched=True,
                                               mesh_hashes=hashes,build=BUILD,version=addon.bl_info['version'])))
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
