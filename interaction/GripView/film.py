"""Capture the actual Blender View3D, including the plug-in's POST_PIXEL display.

blender --factory-startup -p 20 30 1536 940 --python-exit-code 1 -P film.py -- sample
blender --factory-startup -p 20 30 1536 940 --python-exit-code 1 -P film.py -- movie [1 2 ...]
"""
import addon_utils
import bpy
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
ARGS = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ['sample']
MODE = ARGS[0]
if MODE not in ('sample', 'movie'):
    raise ValueError('Expected sample or movie')
FRAMES = [1, 22, 35, 48, 101] if MODE == 'sample' else list(range(1, 122))
OUT = ROOT / 'gravity_frames'
if MODE == 'sample':
    OUT /= 'sample'

# Install into this Blender process only. Do not save preferences or the blend.
bpy.context.preferences.view.show_splash = False
installation = tempfile.TemporaryDirectory()
with zipfile.ZipFile(ROOT / 'touchlab_tissue.zip') as package:
    package.extractall(installation.name)
sys.path.insert(0, installation.name)
addon = addon_utils.enable('touchlab_tissue', default_set=True)
assert addon and addon.bl_info['version'] == (1, 23, 0)
assert installation.name in addon.__file__
bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'Gravity.blend'))


def configure(view, scene):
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


def sequence():
    win = bpy.context.window
    scenes = {int(s.name[:2]): s for s in bpy.data.scenes if s.name[:2].isdigit()}
    selected = list(map(int, ARGS[1:])) or sorted(scenes)
    assert selected and all(i in scenes for i in selected), list(scenes)
    area = max((a for a in win.screen.areas if a.type == 'VIEW_3D'),
               key=lambda a: a.width * a.height)
    view = area.spaces.active
    completed = None

    def drawn():
        # This callback was registered after the add-on. A matching draw is
        # required even on a slow GPU. The next timer tick runs after swap.
        nonlocal completed
        ctx = bpy.context
        if (ctx.area == area and ctx.region_data.view_perspective == 'CAMERA'
                and ctx.space_data.camera == ctx.scene.camera):
            completed = ctx.scene.as_pointer(), ctx.scene.frame_current

    handler = bpy.types.SpaceView3D.draw_handler_add(drawn, (), 'WINDOW', 'POST_PIXEL')
    try:
        for number in selected:
            scene = scenes[number]
            assert scene.camera and scene.camera.data.type == 'ORTHO'
            assert scene.frame_start <= 1 and scene.frame_end >= max(FRAMES)
            win.scene = scene
            configure(view, scene)
            folder = OUT / f'{number:02d}'
            folder.mkdir(parents=True, exist_ok=True)
            manifest = dict(scene=scene.name, camera=scene.camera.name,
                            plugin=addon.bl_info['version'], frames=[])
            progress = folder / 'capture.json'
            progress.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf8')
            area.tag_redraw()
            yield .35
            print('VIEW', scene.name, area.width, area.height, flush=True)
            for frame in FRAMES:
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                completed = None
                expected = (scene.as_pointer(), frame)
                area.tag_redraw()
                deadline = time.monotonic() + 15.
                yield .015
                while completed != expected:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'No matching draw for {scene.name} frame {frame}')
                    area.tag_redraw()
                    yield .01
                assert win.scene == scene and scene.frame_current == frame
                target = folder / f'{frame:03d}.png'
                with bpy.context.temp_override(window=win, area=area):
                    outcome = bpy.ops.screen.screenshot_area(filepath=str(target))
                if outcome != {'FINISHED'} or not target.is_file():
                    raise RuntimeError(f'Capture failed for {target}')
                manifest['frames'].append(frame)
                if frame % 20 == 0 or MODE == 'sample' or frame == FRAMES[-1]:
                    print(f'{number:02d} / {frame:03d}', flush=True)
            progress.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf8')
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    print('PASS', MODE, len(selected)*len(FRAMES), flush=True)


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
