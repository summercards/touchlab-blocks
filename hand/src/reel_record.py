"""Record the live solid viewport in a separate Blender process only."""
from pathlib import Path
import bpy,sys,time,importlib.util,traceback,json,os
root=Path(__file__).resolve().parents[1];s=bpy.context.scene;ctx=bpy.context
assert '--reel-capture' in sys.argv and not bpy.app.background and not getattr(bpy.types,'blendermcp_server',None)
assert Path(bpy.data.filepath).resolve() in [(root/'review/reel_stage.blend').resolve(),(root/'TouchLab_Gray.blend').resolve()] and s.get('tl_gray_v23')
folder=root/'review'/sys.argv[sys.argv.index('--reel-capture')+1];assert folder.parent==root/'review' and folder.name.startswith('reel_')
folder.mkdir(exist_ok=True);full='--full' in sys.argv
key='touchlab_gray';src=root/(key+'.py');assert bpy.data.texts[src.name].as_string().strip()==src.read_text('utf8').strip()
spec=importlib.util.spec_from_file_location(key,src);m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m);m.register()
if bpy.app.timers.is_registered(m._time_step):bpy.app.timers.unregister(m._time_step)
a=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width);sp=a.spaces.active;reg=next(r for r in a.regions if r.type=='WINDOW')
sp.region_3d.view_perspective='CAMERA';sp.camera=s.camera;sp.overlay.show_overlays=False;sp.show_gizmo=False;sp.shading.type='SOLID';sp.shading.color_type='OBJECT'
s.render.resolution_percentage=100 if full else 50;s.display.render_aa='8' if full else '5'
frames=[1,28,47,70,102,136,155,188,198,210,231,247,260,271,306,329,340,361,385,407,436,468,480,501,523,544,582,599,623,655,673,693,710,720]
if '--frames' in sys.argv:frames=list(map(int,sys.argv[sys.argv.index('--frames')+1].split(',')))

def capture():
    try:
        start=time.perf_counter();print('RECORD',folder,'AA',s.display.render_aa,'view',sp.shading.studio_light,sp.shading.color_type,flush=True)
        with ctx.temp_override(area=a,region=reg):
            for f in range(1,721):
                if not full and f not in frames and f<337:continue
                s.frame_set(f);ctx.view_layer.update();ctx.view_layer.update();assert not m._error, m._error
                if not full and f not in frames:continue
                path=folder/('%04d.png'%f)
                if path.is_file() and path.stat().st_size>20000:continue
                s.render.filepath=str(path)
                assert bpy.ops.render.opengl(write_still=True,view_context=True)=={'FINISHED'} and path.is_file()
                if f%24==0 or not full or f==1: print('REC',f,round(time.perf_counter()-start,2),m._live.station,m._live.hits,round(m._live.dent,2),round(m._live.drag,2),flush=True)
        print('RECORD_COMPLETE',len(list(folder.glob('*.png'))),flush=True)
    except Exception:traceback.print_exc()
    m.unregister();bpy.ops.wm.quit_blender();return None
bpy.app.timers.register(capture,first_interval=.55)
