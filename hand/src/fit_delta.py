"""Show just the source of the banana difference, no edits."""
import bpy,sys,hashlib, json
from pathlib import Path
root=Path(__file__).resolve().parents[1] if bpy.app.background else Path(base)
src=(root/'src/fit_snapshot.py').read_text('utf8').split('act=w.animation_data.action')[0].replace('return digest(result)','return result')
exec(compile(src,'definitions','exec'))
record=ob_hash(it)
print('banana',record[:19]);print('data',record[19:])
print('selected',sorted(a.name for a in s.objects if a.select_get()),'anim',bool(it.animation_data),'dims',tuple(it.dimensions),'active',ctx.view_layer.objects.active.name)
if not bg:
    area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
    v=area.spaces.active.region_3d
    print('current view:',tuple(v.view_rotation),v.view_distance,v.view_perspective,'solver',sys.modules['_touchlab_grip_session']._live.finger_gap)
