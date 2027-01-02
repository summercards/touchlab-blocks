"""Run in an isolated Blender UI window. Capture the actual add-on's 3D View."""
import sys,bpy,traceback,addon_utils,math
from pathlib import Path
bpy.context.preferences.view.show_splash=False
root=Path(__file__).resolve().parent
import tempfile,zipfile
temp=tempfile.TemporaryDirectory()
with zipfile.ZipFile(root/'touchlab_tissue.zip') as z:z.extractall(temp.name)
sys.path.insert(0,temp.name)
t=addon_utils.enable('touchlab_tissue',default_set=True)
assert t and t.bl_info['version']==(1,23,0) and temp.name in t.__file__
from touchlab_tissue import monitor
bpy.ops.wm.open_mainfile(filepath=str(root/'GripView.blend'))
(root/'frames').mkdir(exist_ok=True)
def sequence():
    s,b=bpy.data.scenes
    area=next(a for a in bpy.context.screen.areas if a.type=='VIEW_3D')
    space=area.spaces.active
    space.show_region_header=False
    space.show_region_toolbar=False
    space.region_3d.view_camera_zoom=10.
    space.region_3d.view_camera_offset=(0.,-.052)
    print('view',area.width,area.height,flush=True)
    def shot(name):
        with bpy.context.temp_override(area=area):
            bpy.ops.screen.screenshot_area(filepath=str(root/(name+'.png')))
        print('captured',name,flush=True)
    yield .6
    shot('load')
    assert monitor.state(s) is not None
    if 'movie' in sys.argv:
        s['palm620_manual']=True
        s.tl_inspect.skin=True
        for j in range(90):
            def ramp(x):
                u=min(1.,max(0.,x))
                return u*u*(3-2*u)
            s['palm620_force']=ramp(j/28)*(1-.8*ramp((j-68)/21))
            for k,peak in enumerate((.94,.65,.42,.17,.75)):
                s['palm620_d%d'%k]=peak+(1.-peak)*ramp((j-43)/21.)
            s.update_tag()
            bpy.context.view_layer.update()
            area.tag_redraw()
            yield .25 if j==0 else .053
            shot('frames/a%03d'%j)
        s['palm620_manual']=False
        s['palm620_force']=1.
        s.tl_inspect.skin=False
        s.update_tag()
    bpy.context.window.scene=b
    space.shading.color_type='MATERIAL'
    for f in ([1,23,60,81,92,109,135] if 'movie' not in sys.argv else range(1,136)):
        b.frame_set(f)
        area.tag_redraw()
        yield .45 if f==1 else .105
        shot('frames/b%03d'%f)
    bpy.context.window.scene=s
    s.frame_set(60)
    space.shading.color_type='VERTEX'
    space.show_region_ui=True
    yield .5
    for r in area.regions:
        if r.type=='UI':
            try:
                with bpy.context.temp_override(area=area,region=r):
                    r.active_panel_category='Tissue'
                    print('category',r.active_panel_category,flush=True)
                    r.tag_redraw()
                    area.tag_redraw()
            except Exception as e:print(e,flush=True)
    yield .4
    shot('panel')
    addon_utils.disable('touchlab_tissue',default_set=True)
    assert not monitor._handles
    print('PASS',flush=True)
def run():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
it=sequence()
bpy.app.timers.register(run,first_interval=.7)

