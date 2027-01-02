"""Actual fixed-camera View3D captures, with and without TouchLab diagnostics.

blender --factory-startup -p 20 30 1536 940 --python-exit-code 1 -P film_pickup.py -- sample
Replace sample with clean, debug or both to record full takes.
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
if MODE not in ('sample', 'clean', 'debug', 'both', 'controls', 'all'):
    raise ValueError(MODE)
TAKES = ('clean', 'debug') if MODE in ('sample', 'both') else (MODE,)
if MODE in ('controls','all'):
    TAKES = (('clean','debug') if MODE=='all' else ())+('weak','release','slick')
FRAMES = [1, 36, 59, 83, 104, 136, 174] if MODE == 'sample' else list(range(1, 182))
OUT = ROOT / 'pickup_frames'
if MODE == 'sample':
    OUT /= 'sample'

bpy.context.preferences.view.show_splash = False
installation = tempfile.TemporaryDirectory()
with zipfile.ZipFile(ROOT / 'touchlab_tissue.zip') as package:
    package.extractall(installation.name)
sys.path.insert(0, installation.name)
addon = addon_utils.enable('touchlab_tissue', default_set=True)
assert addon and addon.bl_info['version'] == (1, 24, 0)
assert installation.name in addon.__file__
bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'Pickup.blend'))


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
        digest.update(v)
        digest.update(np.asarray(obj.matrix_world, dtype='f'))
    return digest.hexdigest()


def sequence():
    win = bpy.context.window
    scene = win.scene
    assert scene.camera and scene.frame_start <= 1 and scene.frame_end >= max(FRAMES)
    meshes = sorted((o for o in scene.objects if o.type == 'MESH' and
                     o.get('palm620') in ('hand', 'gel')), key=lambda o:o.name)
    if not meshes:
        meshes = sorted((o for o in scene.objects if o.type == 'MESH'), key=lambda o:o.name)
    assert meshes
    area = max((a for a in win.screen.areas if a.type == 'VIEW_3D'),
               key=lambda a: a.width * a.height)
    view = area.spaces.active
    completed = None

    def drawn():
        nonlocal completed
        ctx = bpy.context
        if (ctx.area == area and ctx.region_data.view_perspective == 'CAMERA'
                and ctx.space_data.camera == scene.camera and ctx.scene == scene):
            completed = scene.frame_current, bool(scene.tl_inspect.enabled)

    handler = bpy.types.SpaceView3D.draw_handler_add(drawn, (), 'WINDOW', 'POST_PIXEL')
    try:
        for take in TAKES:
            debug = take == 'debug'
            scene['tp_grip'] = .55 if take=='weak' else 1.
            scene['tp_release'] = take=='release'
            scene['tp_mu'] = .01 if take=='slick' else .68
            configure(view, scene, debug)
            folder = OUT / take
            folder.mkdir(parents=True, exist_ok=True)
            manifest = dict(scene=scene.name, camera=scene.camera.name, take=take,
                            plugin=addon.bl_info['version'], frames=[], mesh_hashes=[])
            progress = folder / 'capture.json'
            progress.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf8')
            area.tag_redraw()
            yield .35
            print('VIEW', scene.name, area.width, area.height, flush=True)
            for frame in FRAMES:
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                completed = None
                area.tag_redraw()
                deadline = time.monotonic() + 15.
                yield .015
                while completed != (frame, debug):
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'No matching draw for {take} frame {frame}')
                    area.tag_redraw()
                    yield .01
                assert win.scene == scene and scene.frame_current == frame
                camera = np.asarray(view.region_3d.perspective_matrix).round(6).tolist()
                if manifest.setdefault('projection', camera) != camera:
                    raise RuntimeError(f'Camera changed at frame {frame}')
                target = folder / f'{frame:03d}.png'
                with bpy.context.temp_override(window=win, area=area):
                    outcome = bpy.ops.screen.screenshot_area(filepath=str(target))
                if outcome != {'FINISHED'} or not target.is_file():
                    raise RuntimeError(f'Capture failed for {target}')
                manifest['frames'].append(frame)
                manifest['mesh_hashes'].append(geometry_signature(meshes))
                if frame % 20 == 0 or MODE == 'sample' or frame == FRAMES[-1]:
                    print(f'{take} / {frame:03d}', flush=True)
            progress.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf8')
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    print('PASS', MODE, len(TAKES)*len(FRAMES), flush=True)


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
